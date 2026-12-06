/*
 * Coefficient-level shim over the classic libjpeg API.
 *
 * Compiled by cffi in API mode against the installed libjpeg-turbo headers, so
 * the struct layouts below are whatever the linked library really uses.
 * md_abi_probe() records the sizes and offsets that a future pure-ABI cdef
 * would have to reproduce; the Python layer cross-checks them against its own
 * marker parsing, which catches a mismatched library loudly.
 *
 * Only the classic libjpeg API is used here.  The TurboJPEG API (libturbojpeg)
 * offers no coefficient access at all, and statically embeds the engine: it
 * exports no jpeg_* symbol, so it must never be the library we load.
 */

#include <errno.h>
#include <limits.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <jconfig.h>
#include <jpeglib.h>
#include <jerror.h>
#include <jmorecfg.h>

/*
 * Two libjpeg ABIs are in use.  The v6b ABI (`JPEG_LIB_VERSION 62`, what Debian
 * ships as `libjpeg62-turbo-dev`) has no smart-scaling support: it carries a
 * single `min_DCT_scaled_size`, and `jpeg_width`/`jpeg_height` exist only from
 * `JPEG_LIB_VERSION 70` on.  The macros below keep the two paths equivalent:
 * where there is no scaling, the one field is always DCTSIZE and the encoder
 * derives its block grid from `image_width`, so there is nothing to set.
 */
#if JPEG_LIB_VERSION >= 70
#define md_min_DCT_is_flat(cinfo)                                            \
  ((cinfo)->min_DCT_h_scaled_size == DCTSIZE &&                              \
   (cinfo)->min_DCT_v_scaled_size == DCTSIZE)
#define md_set_jpeg_dims(cinfo, w, h)                                        \
  ((cinfo)->jpeg_width = (w), (cinfo)->jpeg_height = (h))
#else
#define md_min_DCT_is_flat(cinfo) ((cinfo)->min_DCT_scaled_size == DCTSIZE)
#define md_set_jpeg_dims(cinfo, w, h)                                        \
  ((void)(w), (void)(h))
#endif

/*
 * The memory source and destination managers are the other place where the v6b
 * build hides an API the library really has: jpeglib.h declares jpeg_mem_src
 * and jpeg_mem_dest only for `JPEG_LIB_VERSION >= 80 || MEM_SRCDST_SUPPORTED`,
 * and Debian's libjpeg62-turbo-dev defines neither (its jconfig.h even leaves
 * MEM_SRCDST_SUPPORTED undefined at version 80).  Both symbols are exported by
 * every libjpeg-turbo since 1.5, so declare them here.  A genuine IJG v6b has
 * no such symbols: say so here rather than at link time.
 */
#if !(JPEG_LIB_VERSION >= 80 || defined(MEM_SRCDST_SUPPORTED))
# ifdef LIBJPEG_TURBO_VERSION
EXTERN(void) jpeg_mem_dest(j_compress_ptr cinfo, unsigned char **outbuffer,
                           unsigned long *outsize);
EXTERN(void) jpeg_mem_src(j_decompress_ptr cinfo, const unsigned char *inbuffer,
                          unsigned long insize);
# else
#  error "this libjpeg has no jpeg_mem_src / jpeg_mem_dest: build against libjpeg-turbo (Debian libjpeg62-turbo-dev, Ubuntu libjpeg-turbo8-dev)"
# endif
#endif

#define md_max(a, b) ((a) > (b) ? (a) : (b))

typedef struct md_ctx {
  struct jpeg_decompress_struct cinfo;
  struct jpeg_compress_struct dst; /* live while writing == 1 */
  struct {
    struct jpeg_error_mgr pub;
    jmp_buf jump;
  } err;
  jvirt_barray_ptr *coef_arrays; /* returned by jpeg_read_coefficients */
  jvirt_barray_ptr *canvas;      /* destination coefficient store */
  JDIMENSION canvas_w[MAX_COMPONENTS];  /* canvas block grid, computed here */
  JDIMENSION canvas_h[MAX_COMPONENTS];
  JDIMENSION canvas_px_w;        /* canvas raster size */
  JDIMENSION canvas_px_h;
  unsigned char *lib_out;        /* buffer handed to jpeg_mem_dest */
  unsigned long lib_bytes;
  unsigned char *outbuf;         /* our own copy of the last encoded stream */
  size_t outlen;
  int writing;
  void *mem_mgr;            /* our jpeg_memory_mgr, when coefficient memory is used */
  int mem_kind;             /* 0 library, 1 file-backed mapping, 2 anonymous mapping */
  long mem_window;          /* resident rows window in bytes, 0 keeps everything */
  char message[JMSG_LENGTH_MAX];
} md_ctx;

/* Recover the context from the error manager embedded in it.  cinfo->client_data
 * is off limits: the default memory manager of libjpeg uses it for itself. */
static md_ctx *md_from_cinfo(j_common_ptr cinfo)
{
  return (md_ctx *)((char *)cinfo->err - offsetof(md_ctx, err.pub));
}

static void md_error_exit(j_common_ptr cinfo)
{
  md_ctx *ctx = md_from_cinfo(cinfo);
  ctx->message[0] = '\0';
  if (cinfo->err->format_message != NULL)
    (*cinfo->err->format_message)(cinfo, ctx->message);
  longjmp(ctx->err.jump, 1);
}

/* Swallow the library's informational chatter; warnings become visible through
 * the Python log once a call fails. */
static void md_emit_message(j_common_ptr cinfo, int msg_level)
{
  (void)cinfo;
  (void)msg_level;
}

/*
 * The library's memory ceiling, on this object.  jpeg_memory_mgr stores it in a
 * signed long, so a request that does not fit in one is refused rather than
 * silently wrapped - which matters on platforms where long is 32 bits.
 */
static int md_set_max_mem(j_common_ptr cinfo, unsigned long long max_mem)
{
  if (max_mem == 0)
    return 0;
  if (max_mem > (unsigned long long)LONG_MAX)
    return -2;
  cinfo->mem->max_memory_to_use = (long)max_mem;
  return 0;
}

static void md_arm_error(md_ctx *ctx)
{
  ctx->err.pub.error_exit = md_error_exit;
  ctx->err.pub.emit_message = md_emit_message;
  ctx->message[0] = '\0';
}

/* Memory failures inside our own manager leave the same way libjpeg errors do:
 * the message is ours, then the longjmp back into the calling md_* function. */
static void md_mem_report(j_common_ptr cinfo, const char *what, const char *reason)
{
  md_ctx *ctx = md_from_cinfo(cinfo);

  if (reason != NULL && reason[0] != '\0')
    snprintf(ctx->message, sizeof(ctx->message), "%s: %s", what, reason);
  else
    snprintf(ctx->message, sizeof(ctx->message), "%s", what);
  longjmp(ctx->err.jump, 1);
}

#include "_memmgr.c"

/*
 * Route an object's allocations through the coefficient manager, so its virtual
 * arrays live in a mapping we control.  The library's own manager block is left
 * allocated: jpeg_destroy calls our self_destruct, never its own, and the block
 * is a couple of hundred bytes per object.
 *
 * kind 0 keeps the library manager; 1 maps a backing file (bounded resident
 * memory at the cost of one write and one read pass of the array); 2 maps
 * anonymous memory, which buys random access at the same cost in RAM.
 */
static int md_install_coef_mem(md_ctx *ctx, j_common_ptr object, int kind,
                               unsigned long long window_bytes)
{
  md_mem *mgr;

  ctx->mem_kind = kind;
  if (kind == 0)
    return 0;
  if (window_bytes > (unsigned long long)LONG_MAX)
    return -2;
  mgr = (md_mem *)ctx->mem_mgr;
  if (mgr == NULL) {
    mgr = (md_mem *)calloc(1, sizeof(*mgr));
    if (mgr == NULL)
      return -1;
    ctx->mem_mgr = mgr;
  }
  /* Re-installing keeps the state: the compressor attaches to the manager that
   * already owns the canvas arrays, and lookups are per manager. */
  md_mem_setup(mgr, kind == 1, (long)window_bytes);
  object->mem = &mgr->pub;
  ctx->mem_window = mgr->window_bytes;
  return 0;
}

md_ctx *md_ctx_new(void)
{
  md_ctx *ctx = (md_ctx *)calloc(1, sizeof(md_ctx));
  return ctx;
}

void md_ctx_free(md_ctx *ctx)
{
  if (ctx == NULL)
    return;
  if (ctx->writing)
    jpeg_destroy_compress(&ctx->dst);
  jpeg_destroy_decompress(&ctx->cinfo);
  /* Both objects were torn down first: their pools and mappings are gone. */
  free(ctx->mem_mgr);
  ctx->mem_mgr = NULL;
  free(ctx->outbuf);
  free(ctx);
}

/* Bytes mapped and released by the coefficient manager, for the harness. */
int md_mem_stats(md_ctx *ctx, long long *mapped, long long *released)
{
  md_mem *mgr = (md_mem *)ctx->mem_mgr;

  if (mgr == NULL)
    return -1;
  *mapped = mgr->mapped_bytes;
  *released = mgr->released_bytes;
  return 0;
}

const char *md_last_error(md_ctx *ctx)
{
  return ctx->message;
}

/* Read a codestream from memory and take its coefficients.  No pixel decoding
 * happens on this path: memory stays at one coefficient store per component.
 * max_mem bounds the library's own allocator (0 keeps the library default);
 * without it libjpeg keeps whole coefficient planes resident. */
int md_read_coeff(md_ctx *ctx, const unsigned char *buf, size_t len,
                  unsigned long long max_mem, int coef_mem,
                  unsigned long long window_bytes)
{
  j_decompress_ptr cinfo = &ctx->cinfo;

  memset(cinfo, 0, sizeof(*cinfo));
  cinfo->err = jpeg_std_error(&ctx->err.pub);
  md_arm_error(ctx);
  jpeg_create_decompress(cinfo);
  if (md_set_max_mem((j_common_ptr)cinfo, max_mem) != 0)
    return -2;
  if (md_install_coef_mem(ctx, (j_common_ptr)cinfo, coef_mem, window_bytes) != 0)
    return -2;

  if (setjmp(ctx->err.jump)) {
    jpeg_destroy_decompress(cinfo);
    ctx->coef_arrays = NULL;
    return -1;
  }

  jpeg_mem_src(cinfo, buf, (unsigned long)len);
  (void)jpeg_read_header(cinfo, TRUE);
  ctx->coef_arrays = jpeg_read_coefficients(cinfo);
  return 0;
}

int md_jpeg_lib_version(void)
{
  return JPEG_LIB_VERSION;
}

size_t md_sizeof_jblock(void)
{
  return sizeof(JBLOCK);
}

int md_image_width(md_ctx *ctx)
{
  return (int)ctx->cinfo.image_width;
}

int md_image_height(md_ctx *ctx)
{
  return (int)ctx->cinfo.image_height;
}

int md_num_components(md_ctx *ctx)
{
  return (int)ctx->cinfo.num_components;
}

int md_precision(md_ctx *ctx)
{
  return (int)ctx->cinfo.data_precision;
}

int md_progressive(md_ctx *ctx)
{
  return ctx->cinfo.progressive_mode ? 1 : 0;
}

int md_restart_interval(md_ctx *ctx)
{
  return (int)ctx->cinfo.restart_interval;
}

int md_max_h_samp(md_ctx *ctx)
{
  return (int)ctx->cinfo.max_h_samp_factor;
}

int md_max_v_samp(md_ctx *ctx)
{
  return (int)ctx->cinfo.max_v_samp_factor;
}

int md_color_space(md_ctx *ctx)
{
  return (int)ctx->cinfo.jpeg_color_space;
}

/* out = {component_id, component_index, h_samp, v_samp, quant_tbl_no,
 *        width_in_blocks, height_in_blocks} */
int md_comp(md_ctx *ctx, int ci, int *out)
{
  jpeg_component_info *compptr;

  if (ci < 0 || ci >= (int)ctx->cinfo.num_components)
    return -1;
  compptr = ctx->cinfo.comp_info + ci;
  out[0] = (int)compptr->component_index;
  out[1] = compptr->h_samp_factor;
  out[2] = compptr->v_samp_factor;
  out[3] = compptr->quant_tbl_no;
  out[4] = (int)compptr->width_in_blocks;
  out[5] = (int)compptr->height_in_blocks;
  return 0;
}

/* The quantization table in natural (linear, not zig-zag) order.
 * Returns 0 when the table exists, 1 when the slot is empty. */
int md_quant_table(md_ctx *ctx, int idx, int *out)
{
  JQUANT_TBL *tbl;
  int i;

  if (idx < 0 || idx >= 4)
    return -1;
  tbl = ctx->cinfo.quant_tbl_ptrs[idx];
  if (tbl == NULL)
    return 1;
  for (i = 0; i < DCTSIZE2; i++)
    out[i] = (int)tbl->quantval[i];
  return 0;
}

/*
 * Copy coefficient rows [row, row + nrows) of component ci into dst, which
 * holds nrows * width_in_blocks * 64 signed shorts.
 *
 * The rows of a coefficient array are not contiguous in memory, hence the copy
 * instead of a pointer hand-off.  Keep windows at or below v_samp_factor rows:
 * that is the row-group granularity the virtual array manager works with, and
 * it is what keeps memory bounded on a large canvas.
 */
int md_coef_copy(md_ctx *ctx, int ci, unsigned int row, unsigned int nrows,
                 short *dst)
{
  j_decompress_ptr cinfo = &ctx->cinfo;
  jpeg_component_info *compptr;
  JBLOCKARRAY buf;
  size_t rowbytes;
  unsigned int i;

  if (ctx->coef_arrays == NULL)
    return -1;
  if (ci < 0 || ci >= (int)cinfo->num_components)
    return -1;
  compptr = cinfo->comp_info + ci;
  if (row + nrows > compptr->height_in_blocks)
    return -2;

  buf = (*cinfo->mem->access_virt_barray)((j_common_ptr)cinfo,
                                          ctx->coef_arrays[ci], row, nrows,
                                          FALSE);
  rowbytes = (size_t)compptr->width_in_blocks * sizeof(JBLOCK);
  for (i = 0; i < nrows; i++)
    memcpy(dst + (size_t)i * compptr->width_in_blocks * DCTSIZE2, buf[i],
           rowbytes);
  return 0;
}

/*
 * The canvas: the coefficient store of the image being assembled.
 *
 * A canvas is a decompress object that owns no codestream.  It exists only to
 * hold virtual coefficient arrays sized from the output image, because
 * jpeg_copy_critical_parameters() copies the sampling factors but not the block
 * grid: the compressor derives that grid inside jpeg_write_coefficients(), from
 * jpeg_width and jpeg_height on the v7 ABI (from image_width on the v6b ABI),
 * which it reads without recomputing (initial_setup
 * skips jpeg_calc_jpeg_dimensions when transcode_only is set).  Sizing the
 * canvas from the compressor before that point reads uninitialized values, which
 * is how a request_virt_barray(blocksperrow = 0) and a SIGFPE in jmemmgr happen.
 */

/* The arithmetic of jcmaster.c initial_setup(), kept in one place. */
static JDIMENSION md_blocks(JDIMENSION pixels, int samp, int max_samp)
{
  long numerator = (long)pixels * (long)samp;
  long denominator = (long)(max_samp * DCTSIZE);

  return (JDIMENSION)((numerator + denominator - 1) / denominator);
}

/*
 * Open a canvas of pixel size width x height with the component specs given as
 * (h_samp_factor, v_samp_factor, quant_tbl_no) triples.  The resident window is
 * one iMCU row group per component, the pattern transupp.c uses; rows must then
 * be touched in increasing order, which is also the cure for the "Bogus virtual
 * array access" failure a hand-windowed destination array runs into.
 */
int md_canvas_open(md_ctx *self, unsigned int width, unsigned int height,
                   int ncomp, const int *specs, int pre_zero,
                   unsigned long long max_mem, int coef_mem,
                   unsigned long long window_bytes)
{
  j_decompress_ptr cinfo = &self->cinfo;
  int ci;
  int max_h = 1, max_v = 1;

  if (ncomp < 1 || ncomp > MAX_COMPONENTS || width == 0 || height == 0)
    return -2;

  memset(cinfo, 0, sizeof(*cinfo));
  cinfo->err = jpeg_std_error(&self->err.pub);
  md_arm_error(self);
  jpeg_create_decompress(cinfo);
  if (md_set_max_mem((j_common_ptr)cinfo, max_mem) != 0)
    return -2;
  if (md_install_coef_mem(self, (j_common_ptr)cinfo, coef_mem, window_bytes) != 0)
    return -2;
  self->canvas = NULL;

  if (setjmp(self->err.jump))
    return -1;

  cinfo->image_width = (JDIMENSION)width;
  cinfo->image_height = (JDIMENSION)height;
  cinfo->num_components = ncomp;
  cinfo->comp_info = (jpeg_component_info *)(*cinfo->mem->alloc_small)(
      (j_common_ptr)cinfo, JPOOL_IMAGE, ncomp * sizeof(jpeg_component_info));

  for (ci = 0; ci < ncomp; ci++) {
    max_h = md_max(max_h, specs[3 * ci]);
    max_v = md_max(max_v, specs[3 * ci + 1]);
  }
  cinfo->max_h_samp_factor = (JDIMENSION)max_h;
  cinfo->max_v_samp_factor = (JDIMENSION)max_v;

  for (ci = 0; ci < ncomp; ci++) {
    jpeg_component_info *compptr = cinfo->comp_info + ci;
    compptr->component_index = ci;
    compptr->component_id = ci;
    compptr->h_samp_factor = specs[3 * ci];
    compptr->v_samp_factor = specs[3 * ci + 1];
    compptr->quant_tbl_no = specs[3 * ci + 2];
    compptr->width_in_blocks = md_blocks(cinfo->image_width, specs[3 * ci], max_h);
    compptr->height_in_blocks = md_blocks(cinfo->image_height, specs[3 * ci + 1], max_v);
    self->canvas_w[ci] = compptr->width_in_blocks;
    self->canvas_h[ci] = compptr->height_in_blocks;
  }
  self->canvas_px_w = cinfo->image_width;
  self->canvas_px_h = cinfo->image_height;

  self->canvas = (jvirt_barray_ptr *)(*cinfo->mem->alloc_small)(
      (j_common_ptr)cinfo, JPOOL_IMAGE, sizeof(jvirt_barray_ptr) * ncomp);
  for (ci = 0; ci < ncomp; ci++) {
    self->canvas[ci] = (*cinfo->mem->request_virt_barray)(
        (j_common_ptr)cinfo, JPOOL_IMAGE, pre_zero ? TRUE : FALSE,
        self->canvas_w[ci], self->canvas_h[ci],
        cinfo->comp_info[ci].v_samp_factor);
  }
  (*cinfo->mem->realize_virt_arrays)((j_common_ptr)cinfo);
  return 0;
}

/* Geometry of the canvas, as opened: pixel size then block grid per component. */
int md_canvas_comp(md_ctx *self, int ci, int *out)
{
  if (self->canvas == NULL || ci < 0 || ci >= (int)self->cinfo.num_components)
    return -1;
  out[0] = (int)self->canvas_px_w;
  out[1] = (int)self->canvas_px_h;
  out[2] = self->cinfo.comp_info[ci].h_samp_factor;
  out[3] = self->cinfo.comp_info[ci].v_samp_factor;
  out[4] = (int)self->canvas_w[ci];
  out[5] = (int)self->canvas_h[ci];
  out[6] = (int)self->cinfo.max_h_samp_factor;
  out[7] = (int)self->cinfo.max_v_samp_factor;
  return 0;
}

/*
 * Prepare the compressor for the canvas, taking parameters from one of the
 * tiles.  All tiles have been checked to agree on sampling and quantization by
 * the caller, so any of them describes the canvas.  Both image_width and
 * jpeg_width have to be moved: the transcode path reads the second one.
 */
int md_canvas_write_begin(md_ctx *self, md_ctx *tile, int optimize_coding,
                          unsigned long long max_mem, unsigned int restart_interval)
{
  if (self->canvas == NULL || tile->coef_arrays == NULL)
    return -1;
  if (tile->cinfo.num_components != self->cinfo.num_components)
    return -2;

  memset(&self->dst, 0, sizeof(self->dst));
  self->dst.err = jpeg_std_error(&self->err.pub);
  md_arm_error(self);
  jpeg_create_compress(&self->dst);
  if (md_set_max_mem((j_common_ptr)&self->dst, max_mem) != 0)
    return -2;
  /* The encoder reads the canvas through its own object, so it must use the
   * manager that allocated the canvas arrays. */
  if (md_install_coef_mem(self, (j_common_ptr)&self->dst, self->mem_kind,
                          (unsigned long long)(self->mem_window < 0 ? 0 : self->mem_window)) != 0)
    return -2;
  self->writing = 1;

  if (setjmp(self->err.jump))
    return -1;

  /* DCT scaling is out of scope: a scaled source carries a min_DCT size other
   * than 8 and its block grid would not match the canvas grid. */
  if (!md_min_DCT_is_flat(&tile->cinfo))
    return -3;

  jpeg_mem_dest(&self->dst, &self->lib_out, &self->lib_bytes);
  jpeg_copy_critical_parameters(&tile->cinfo, &self->dst);
  self->dst.image_width = self->canvas_px_w;
  self->dst.image_height = self->canvas_px_h;
  md_set_jpeg_dims(&self->dst, self->canvas_px_w, self->canvas_px_h);
  self->dst.optimize_coding = optimize_coding ? TRUE : FALSE;
  /* A restart interval makes the encoder flush every N MCUs and write RSTn,
   * which is what lets a band boundary become a legal reset point.  The count
   * is in MCUs and the caller keeps it inside the 16-bit DRI field. */
  self->dst.restart_interval = restart_interval;
  self->dst.restart_in_rows = 0;
  return 0;
}

/*
 * Copy a window of blocks from a tile into the canvas, the shape transupp.c
 * do_drop() uses: one row group at a time, a column window inside each row.
 */
int md_canvas_paste(md_ctx *self, md_ctx *from, int ci,
                    unsigned int dst_row, unsigned int src_row,
                    unsigned int nrows, unsigned int dst_col,
                    unsigned int src_col, unsigned int ncols)
{
  JBLOCKARRAY dbuf, sbuf;
  unsigned int k;

  if (self->canvas == NULL || from->coef_arrays == NULL)
    return -1;
  if (ci < 0 || ci >= (int)self->cinfo.num_components)
    return -1;
  if (dst_row + nrows > (unsigned int)self->canvas_h[ci] ||
      src_row + nrows > (unsigned int)from->cinfo.comp_info[ci].height_in_blocks)
    return -2;
  if (dst_col + ncols > (unsigned int)self->canvas_w[ci] ||
      src_col + ncols > (unsigned int)from->cinfo.comp_info[ci].width_in_blocks)
    return -2;
  if (from->cinfo.comp_info[ci].h_samp_factor !=
          self->cinfo.comp_info[ci].h_samp_factor ||
      from->cinfo.comp_info[ci].v_samp_factor !=
          self->cinfo.comp_info[ci].v_samp_factor)
    return -3;

  if (setjmp(self->err.jump))
    return -1;

  /* The canvas belongs to the canvas object's memory manager, never to the
   * compressor that eventually encodes it. */
  dbuf = (*self->cinfo.mem->access_virt_barray)((j_common_ptr)&self->cinfo,
                                                self->canvas[ci], dst_row, nrows,
                                                TRUE);
  sbuf = (*from->cinfo.mem->access_virt_barray)((j_common_ptr)&from->cinfo,
                                                from->coef_arrays[ci], src_row,
                                                nrows, FALSE);
  for (k = 0; k < nrows; k++)
    memcpy(dbuf[k] + dst_col, sbuf[k] + src_col, (size_t)ncols * sizeof(JBLOCK));
  return 0;
}

/* Write coefficient rows held in memory straight into a window of the canvas. */
int md_canvas_put_rows(md_ctx *self, int ci, unsigned int dst_row,
                       unsigned int nrows, unsigned int dst_col,
                       unsigned int ncols, const short *values)
{
  JBLOCKARRAY dbuf;
  unsigned int k;

  if (self->canvas == NULL)
    return -1;
  if (ci < 0 || ci >= (int)self->cinfo.num_components)
    return -1;
  if (dst_row + nrows > (unsigned int)self->canvas_h[ci] ||
      dst_col + ncols > (unsigned int)self->canvas_w[ci])
    return -2;

  if (setjmp(self->err.jump))
    return -1;

  dbuf = (*self->cinfo.mem->access_virt_barray)((j_common_ptr)&self->cinfo,
                                                self->canvas[ci], dst_row, nrows,
                                                TRUE);
  for (k = 0; k < nrows; k++)
    memcpy(dbuf[k] + dst_col, values + (size_t)k * ncols * DCTSIZE2,
           (size_t)ncols * sizeof(JBLOCK));
  return 0;
}

/* Zero a window of the canvas: the uncovered part of an edge tile. */
int md_canvas_zero(md_ctx *self, int ci, unsigned int dst_row, unsigned int nrows,
                   unsigned int dst_col, unsigned int ncols)
{
  JBLOCKARRAY dbuf;
  unsigned int k;

  if (self->canvas == NULL)
    return -1;
  if (ci < 0 || ci >= (int)self->cinfo.num_components)
    return -1;
  if (dst_row + nrows > (unsigned int)self->canvas_h[ci] ||
      dst_col + ncols > (unsigned int)self->canvas_w[ci])
    return -2;

  if (setjmp(self->err.jump))
    return -1;

  dbuf = (*self->cinfo.mem->access_virt_barray)((j_common_ptr)&self->cinfo,
                                                self->canvas[ci], dst_row, nrows,
                                                TRUE);
  for (k = 0; k < nrows; k++)
    memset(dbuf[k] + dst_col, 0, (size_t)ncols * sizeof(JBLOCK));
  return 0;
}

/*
 * Writing the codestream to a file descriptor instead of a memory buffer.
 *
 * `jpeg_mem_dest` is convenient, but it keeps the whole codestream resident
 * until the caller has copied it out, so the peak of a run carries the output on
 * top of the canvas.  The manager below is the same shape as the library's own
 * `jpeg_stdio_dest` -- `init_destination`, `empty_output_buffer`,
 * `term_destination` over one fixed buffer -- with an unbuffered `write(2)`
 * behind it: the bytes leave as the encoder produces them and none of the stream
 * stays in memory.  It also uses no API the v6b build hides, unlike
 * `jpeg_mem_dest`, so the streamed path works on both ABIs.
 *
 * `carry` is a block of already-encoded segments, the APP and COM segments of the
 * first tile, that belongs right after `SOI`.  The encoder writes `SOI` as the
 * first two bytes of the stream and its tables straight after them, so the
 * injection happens on the first block handed to the file: `SOI`, the carried
 * segments, then everything else.  The entropy bytes are untouched, which is what
 * keeps the two write paths byte-compatible for the band splice.
 */
#define MD_OUTPUT_BUFFER_SIZE 16384

typedef struct md_dest_mgr {
  struct jpeg_destination_mgr pub; /* public fields, must stay first */
  int fd;
  unsigned char *buffer;
  size_t bytes;                 /* bytes that reached the descriptor */
  const unsigned char *carry;   /* segments to inject after SOI, may be NULL */
  size_t carry_len;
  int carried;                  /* the injection has happened */
  int failed;                   /* errno of the failed write, 0 while fine */
} md_dest_mgr, *md_dest_ptr;

/* Record why the write stopped and raise it as a library error: our error
 * manager longjmps back to the setjmp of the write call, which turns the code
 * into a message the Python layer reports. */
static void md_dest_fail(j_compress_ptr cinfo, md_dest_ptr dest, int code)
{
  dest->failed = code;
  ERREXIT(cinfo, JERR_FILE_WRITE);
}

/* One write(2) loop.  A short write is a partial buffer and is resumed; EINTR is
 * retried; anything else is a real error. */
static void md_dest_write(j_compress_ptr cinfo, md_dest_ptr dest,
                          const unsigned char *data, size_t count)
{
  while (count > 0) {
    ssize_t done = write(dest->fd, data, count);
    if (done > 0) {
      dest->bytes += (size_t)done;
      data += (size_t)done;
      count -= (size_t)done;
      continue;
    }
    if (done < 0 && errno == EINTR)
      continue;
    md_dest_fail(cinfo, dest, done < 0 ? errno : EIO);
    return; /* not reached: ERREXIT does not return */
  }
}

/* Hand one block of the codestream to the descriptor, injecting the carried
 * segments between the `SOI` bytes and the tables on the first block. */
static void md_dest_emit(j_compress_ptr cinfo, md_dest_ptr dest,
                         const unsigned char *data, size_t count)
{
  size_t head = 0;

  if (!dest->carried) {
    dest->carried = 1;
    if (dest->carry != NULL && dest->carry_len > 0) {
      if (count < 2 || data[0] != 0xFF || data[1] != 0xD8)
        md_dest_fail(cinfo, dest, EPROTO);
      head = 2;
      md_dest_write(cinfo, dest, data, head);
      md_dest_write(cinfo, dest, dest->carry, dest->carry_len);
    }
  }
  md_dest_write(cinfo, dest, data + head, count - head);
}

static void md_dest_init(j_compress_ptr cinfo)
{
  md_dest_ptr dest = (md_dest_ptr)cinfo->dest;

  dest->pub.next_output_byte = dest->buffer;
  dest->pub.free_in_buffer = MD_OUTPUT_BUFFER_SIZE;
}

static boolean md_dest_empty(j_compress_ptr cinfo)
{
  md_dest_ptr dest = (md_dest_ptr)cinfo->dest;

  md_dest_emit(cinfo, dest, dest->buffer, MD_OUTPUT_BUFFER_SIZE);
  dest->pub.next_output_byte = dest->buffer;
  dest->pub.free_in_buffer = MD_OUTPUT_BUFFER_SIZE;
  return TRUE;
}

/* Nothing to close: `jpeg_finish_compress` writes the `EOI` of a single-scan
 * codestream itself, right after calling this.  Only the tail of the buffer is
 * ours to hand over. */
static void md_dest_term(j_compress_ptr cinfo)
{
  md_dest_ptr dest = (md_dest_ptr)cinfo->dest;
  size_t used = MD_OUTPUT_BUFFER_SIZE - dest->pub.free_in_buffer;

  if (used > 0)
    md_dest_emit(cinfo, dest, dest->buffer, used);
}

/* Undo the compressor half of a write, whichever destination took it. */
static void md_canvas_teardown(md_ctx *self)
{
  jpeg_destroy_compress(&self->dst);
  self->writing = 0;
  self->canvas = NULL;
}

/*
 * The part both write paths share: emit the tables and the entropy-coded scan
 * through whichever destination is installed, then check the block grid the
 * compressor derived.  The caller must have armed the error jump.
 */
static int md_canvas_emit(md_ctx *self)
{
  int ci;

  jpeg_write_coefficients(&self->dst, self->canvas);

  /* The compressor has now derived its own block grid from jpeg_width and the
   * sampling factors.  If that grid is not the one the canvas was allocated
   * with, every paste was placed on the wrong plane: refuse the bytes. */
  for (ci = 0; ci < (int)self->cinfo.num_components; ci++) {
    if (self->dst.comp_info[ci].width_in_blocks != self->canvas_w[ci] ||
        self->dst.comp_info[ci].height_in_blocks != self->canvas_h[ci]) {
      strcpy(self->message,
             "the encoder block grid does not match the canvas grid");
      return -4;
    }
  }

  jpeg_finish_compress(&self->dst);
  return 0;
}

/* Emit the tables and the entropy-coded scan, then keep the bytes. */
int md_canvas_write(md_ctx *self)
{
  int code;

  if (!self->writing || self->canvas == NULL)
    return -1;

  if (setjmp(self->err.jump)) {
    md_canvas_teardown(self);
    return -1;
  }

  code = md_canvas_emit(self);
  if (code != 0) {
    md_canvas_teardown(self);
    return code;
  }

  /* The destination buffer belongs to the compress object's pool, so take our
   * own copy before the object goes away. */
  free(self->outbuf);
  self->outbuf = NULL;
  self->outlen = 0;
  if (self->lib_bytes > 0) {
    self->outbuf = (unsigned char *)malloc(self->lib_bytes);
    if (self->outbuf == NULL) {
      strcpy(self->message, "out of memory keeping the encoded stream");
      md_canvas_teardown(self);
      return -3;
    }
    memcpy(self->outbuf, self->lib_out, self->lib_bytes);
    self->outlen = (size_t)self->lib_bytes;
  }
  md_canvas_teardown(self);
  return 0;
}

/*
 * Emit the same bytes onto an open descriptor, as the encoder produces them.
 * Nothing is kept: `md_out_len` reports the count that reached the descriptor and
 * `md_out_ptr` stays NULL.  `carry` is the block to inject after `SOI`, possibly
 * empty.  Returns 0, or a negative code with the reason in the last error.
 */
int md_canvas_write_fd(md_ctx *self, int fd, const unsigned char *carry,
                       size_t carry_len)
{
  md_dest_mgr stream;
  int code;

  if (!self->writing || self->canvas == NULL)
    return -1;

  memset(&stream, 0, sizeof(stream));
  stream.fd = fd;
  stream.carry = (carry_len > 0) ? carry : NULL;
  stream.carry_len = carry_len;
  stream.buffer = (unsigned char *)malloc(MD_OUTPUT_BUFFER_SIZE);
  if (stream.buffer == NULL) {
    strcpy(self->message, "out of memory for the output buffer");
    return -3;
  }
  stream.pub.init_destination = md_dest_init;
  stream.pub.empty_output_buffer = md_dest_empty;
  stream.pub.term_destination = md_dest_term;
  /* md_canvas_write_begin installed the memory destination; this replaces it
   * before jpeg_write_coefficients runs init_destination, so the memory manager
   * never sees a byte. */
  self->dst.dest = &stream.pub;

  if (setjmp(self->err.jump)) {
    if (stream.failed == EPROTO)
      snprintf(self->message, sizeof(self->message),
               "the encoder did not begin the codestream with SOI");
    else if (stream.failed != 0)
      snprintf(self->message, sizeof(self->message),
               "cannot write the codestream: %s", strerror(stream.failed));
    free(stream.buffer);
    md_canvas_teardown(self);
    return -1;
  }

  code = md_canvas_emit(self);
  free(stream.buffer);
  if (code != 0) {
    md_canvas_teardown(self);
    return code;
  }

  free(self->outbuf);
  self->outbuf = NULL;
  self->outlen = stream.bytes;
  md_canvas_teardown(self);
  return 0;
}


unsigned char *md_out_ptr(md_ctx *ctx)
{
  return ctx->outbuf;
}

size_t md_out_len(md_ctx *ctx)
{
  return ctx->outlen;
}

/*
 * Sizes and offsets a pure-ABI cdef would have to reproduce.  Field order is
 * mirrored by ABI_FIELDS in libjpeg.py; a mismatch there is a bug in this file,
 * not in the caller.
 */
void md_abi_probe(int *out)
{
  jpeg_component_info dummy;

  out[0] = (int)sizeof(struct jpeg_decompress_struct);
  out[1] = (int)offsetof(struct jpeg_decompress_struct, mem);
  out[2] = (int)offsetof(struct jpeg_decompress_struct, err);
  out[3] = (int)offsetof(struct jpeg_decompress_struct, image_width);
  out[4] = (int)offsetof(struct jpeg_decompress_struct, image_height);
  out[5] = (int)offsetof(struct jpeg_decompress_struct, num_components);
  out[6] = (int)offsetof(struct jpeg_decompress_struct, comp_info);
  out[7] = (int)offsetof(struct jpeg_decompress_struct, quant_tbl_ptrs);
  out[8] = (int)offsetof(struct jpeg_decompress_struct, progressive_mode);
  out[9] = (int)offsetof(struct jpeg_decompress_struct, restart_interval);
  out[10] = (int)sizeof(jpeg_component_info);
  out[11] = (int)offsetof(jpeg_component_info, component_index);
  out[12] = (int)offsetof(jpeg_component_info, h_samp_factor);
  out[13] = (int)offsetof(jpeg_component_info, v_samp_factor);
  out[14] = (int)offsetof(jpeg_component_info, quant_tbl_no);
  out[15] = (int)offsetof(jpeg_component_info, width_in_blocks);
  out[16] = (int)offsetof(jpeg_component_info, height_in_blocks);
  out[17] = (int)sizeof(JQUANT_TBL);
  out[18] = (int)offsetof(JQUANT_TBL, quantval);
  out[19] = (int)sizeof(JBLOCK);
  out[20] = (int)sizeof(JCOEF);
  /* jvirt_barray_control is an opaque handle: its real definition lives in the
   * private jpegint.h and only the pointer ever crosses the API. */
  out[21] = 0;
  out[22] = (int)sizeof(void *);
  out[23] = (int)sizeof(unsigned int);
  out[24] = (int)sizeof(boolean);
  (void)dummy;
}
