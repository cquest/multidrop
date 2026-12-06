/*
 * A libjpeg memory manager whose virtual arrays live in a backing file.
 *
 * Why this exists: the coefficient-level encoder entry point,
 * jpeg_write_coefficients(), is handed jvirt_barray_ptr arrays and reads them a
 * row group at a time.  The resident cost is therefore the array itself, not the
 * working window, and the distribution build of libjpeg-turbo cannot page it:
 * jmemnobs.c implements jopen_backing_store() as
 * ERREXIT("Backing store not supported"), so lowering max_memory_to_use is an
 * error rather than a trade.  The public struct jpeg_memory_mgr has no
 * backing-store slots to override either, so the only way in is a manager of our
 * own — and since every call goes through its function pointers, the control
 * block layout is ours to define.
 *
 * What this manager does:
 *   - pools: bump-allocated chunks, freed per pool, like the standard manager;
 *   - virtual arrays: one backing file each, mapped with MAP_SHARED, so the
 *     kernel owns paging and the mapping survives any access order (unlike the
 *     standard manager's sliding window, a tile may be pasted in any row order);
 *   - an optional resident window: after a window of rows has been handed out,
 *     the rows behind it are released with madvise(MADV_DONTNEED).  For a shared
 *     file mapping that is safe — modified pages are written back to the file,
 *     and a later touch reloads them — and it is what keeps the measured peak
 *     close to the window instead of the whole array.
 *
 * Only what libjpeg actually calls is implemented; nothing here is reachable
 * from outside the shim.
 */

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

#define MD_POOL_COUNT 4 /* JPOOL_POOL, JPOOL_IMAGE, JPOOL_DETAIL, JPOOL_PERMANENT */
#define MD_CHUNK_SIZE (64u * 1024u)
#define MD_ALIGN(x) (((size_t)(x) + sizeof(double) - 1) & ~(sizeof(double) - 1))

typedef struct md_chunk {
  struct md_chunk *next;
  unsigned char *base;
  size_t used;
  size_t size;
} md_chunk;

typedef struct md_large {
  struct md_large *next;
  void *ptr;
} md_large;

/* Our control block.  The library only ever stores the opaque pointer we hand
 * back and passes it to our own access functions. */
typedef struct md_virt {
  struct md_virt *next;
  j_common_ptr owner;      /* the object that requested it */
  int is_barray;
  int pool_id;
  JDIMENSION rowelems;     /* samples or blocks per row */
  JDIMENSION rows;
  size_t rowbytes;
  int fd;                  /* backing file; -1 when not realized */
  unsigned char *map;      /* whole-array mapping; NULL when not realized */
  size_t maplen;
  JDIMENSION frontier;     /* highest row of the current sweep, plus 1 */
  JDIMENSION trimmed;      /* rows already released to the kernel */
  void **rowptrs;          /* scratch row-pointer array for access() */
  JDIMENSION rowptr_cap;
} md_virt;

typedef struct md_mem {
  struct jpeg_memory_mgr pub; /* must stay first: cinfo->mem points at this */
  md_chunk *chunks[MD_POOL_COUNT];
  md_large *larges[MD_POOL_COUNT];
  md_virt *virts;
  int use_files;              /* 0: anonymous mapping, 1: backing file */
  long window_bytes;          /* resident window per array; 0 keeps everything */
  long long mapped_bytes;     /* total virtual size of the arrays */
  long long released_bytes;   /* bytes handed back with MADV_DONTNEED */
  int failures;               /* allocation or mapping failures, for reporting */
  char reason[128];
} md_mem;

/* The manager lives inside our context; recover it from any cinfo. */
static md_mem *md_mem_of(j_common_ptr cinfo)
{
  return (md_mem *)cinfo->mem;
}

/* Defined in _shim.c: copy the message into the context and longjmp back into
 * the calling md_* function, the same exit path a libjpeg error takes. */
static void md_mem_report(j_common_ptr cinfo, const char *what, const char *reason);

/* Record why the manager gave up, then leave through the object's error_exit.
 * Handing NULL back to the library would crash instead of failing. */
static void md_mem_fail(j_common_ptr cinfo, const char *what)
{
  md_mem *m = md_mem_of(cinfo);

  if (m->reason[0] == '\0') {
    if (errno != 0)
      snprintf(m->reason, sizeof(m->reason), "%s: %s", what, strerror(errno));
    else
      snprintf(m->reason, sizeof(m->reason), "%s", what);
  }
  m->failures++;
  md_mem_report(cinfo, what, m->reason);
}

/* -- pools ----------------------------------------------------------------- */

static void *md_alloc_small(j_common_ptr cinfo, int pool_id, size_t sizeofobject)
{
  md_mem *m = md_mem_of(cinfo);
  md_chunk *chunk;
  size_t need = MD_ALIGN(sizeofobject);

  if (pool_id < 0 || pool_id >= MD_POOL_COUNT) {
    md_mem_fail(cinfo, "bad pool id");
    return NULL;
  }
  chunk = m->chunks[pool_id];
  if (chunk == NULL || chunk->size - chunk->used < need) {
    size_t size = need > MD_CHUNK_SIZE ? need : MD_CHUNK_SIZE;
    md_chunk *fresh = (md_chunk *)malloc(sizeof(*fresh));
    unsigned char *base = (unsigned char *)malloc(size);
    if (fresh == NULL || base == NULL) {
      free(fresh);
      md_mem_fail(cinfo, "out of memory in the coefficient memory manager");
      return NULL;
    }
    fresh->base = base;
    fresh->size = size;
    fresh->used = 0;
    fresh->next = chunk;
    m->chunks[pool_id] = chunk = fresh;
  }
  {
    unsigned char *where = chunk->base + chunk->used;
    chunk->used += need;
    memset(where, 0, need); /* the library relies on cleared small objects */
    return where;
  }
}

static void *md_alloc_large(j_common_ptr cinfo, int pool_id, size_t sizeofobject)
{
  md_mem *m = md_mem_of(cinfo);
  md_large *entry;
  void *ptr;

  if (pool_id < 0 || pool_id >= MD_POOL_COUNT) {
    md_mem_fail(cinfo, "bad pool id");
    return NULL;
  }
  entry = (md_large *)malloc(sizeof(*entry));
  ptr = malloc(sizeofobject);
  if (entry == NULL || ptr == NULL) {
    free(entry);
    md_mem_fail(cinfo, "out of memory for a large allocation");
    return NULL;
  }
  memset(ptr, 0, sizeofobject);
  entry->ptr = ptr;
  entry->next = m->larges[pool_id];
  m->larges[pool_id] = entry;
  return ptr;
}

/* Row-pointer array over one contiguous block: what alloc_sarray/alloc_barray
 * must hand back, since the library indexes it as rows. */
static void **md_alloc_rows(j_common_ptr cinfo, int pool_id, size_t rowbytes,
                            JDIMENSION numrows)
{
  void **rows;
  unsigned char *data;
  JDIMENSION i;

  rows = (void **)md_alloc_small(cinfo, pool_id,
                                 (size_t)(numrows + 1) * sizeof(void *));
  data = (unsigned char *)md_alloc_large(cinfo, pool_id,
                                         (size_t)numrows * MD_ALIGN(rowbytes));
  if (rows == NULL || data == NULL)
    return NULL;
  for (i = 0; i < numrows; i++)
    rows[i] = data + (size_t)i * MD_ALIGN(rowbytes);
  return rows;
}

static JSAMPARRAY md_alloc_sarray(j_common_ptr cinfo, int pool_id,
                                  JDIMENSION samplesperrow, JDIMENSION numrows)
{
  return (JSAMPARRAY)md_alloc_rows(cinfo, pool_id,
                                   (size_t)samplesperrow * sizeof(JSAMPLE), numrows);
}

static JBLOCKARRAY md_alloc_barray(j_common_ptr cinfo, int pool_id,
                                   JDIMENSION blocksperrow, JDIMENSION numrows)
{
  return (JBLOCKARRAY)md_alloc_rows(cinfo, pool_id, (size_t)blocksperrow * sizeof(JBLOCK), numrows);
}

/* -- virtual arrays -------------------------------------------------------- */

static md_virt *md_find_virt(j_common_ptr cinfo, void *ptr)
{
  md_mem *m = md_mem_of(cinfo);
  md_virt *v;

  for (v = m->virts; v != NULL; v = v->next)
    if ((void *)v == ptr)
      return v;
  return NULL;
}

static md_virt *md_request_virt(j_common_ptr cinfo, int pool_id,
                                JDIMENSION rowelems, JDIMENSION numrows,
                                size_t elemsize, int is_barray)
{
  md_mem *m = md_mem_of(cinfo);
  md_virt *v = (md_virt *)md_alloc_small(cinfo, pool_id, sizeof(*v));

  if (v == NULL)
    return NULL;
  if (numrows == 0 || rowelems == 0) {
    md_mem_fail(cinfo, "a virtual array with no rows was requested");
    return NULL;
  }
  v->owner = cinfo;
  v->pool_id = pool_id;
  v->is_barray = is_barray;
  v->rowelems = rowelems;
  v->rows = numrows;
  v->rowbytes = (size_t)rowelems * elemsize;
  v->fd = -1;
  v->next = m->virts;
  m->virts = v;
  return v;
}

static jvirt_sarray_ptr md_request_virt_sarray(j_common_ptr cinfo, int pool_id,
                                               boolean pre_zero,
                                               JDIMENSION samplesperrow,
                                               JDIMENSION numrows,
                                               JDIMENSION maxaccess)
{
  (void)pre_zero;
  (void)maxaccess;
  return (jvirt_sarray_ptr)md_request_virt(cinfo, pool_id, samplesperrow,
                                           numrows, sizeof(JSAMPLE), 0);
}

static jvirt_barray_ptr md_request_virt_barray(j_common_ptr cinfo, int pool_id,
                                               boolean pre_zero,
                                               JDIMENSION blocksperrow,
                                               JDIMENSION numrows,
                                               JDIMENSION maxaccess)
{
  (void)pre_zero;
  (void)maxaccess;
  return (jvirt_barray_ptr)md_request_virt(cinfo, pool_id, blocksperrow,
                                           numrows, sizeof(JBLOCK), 1);
}

static void md_virt_release(md_mem *m, md_virt *v)
{
  md_virt **slot = &m->virts;

  while (*slot != NULL && *slot != v)
    slot = &(*slot)->next;
  if (*slot == NULL)
    return;
  *slot = v->next;
  if (v->map != NULL)
    munmap(v->map, v->maplen);
  if (v->fd >= 0)
    close(v->fd);
  v->map = NULL;
  v->fd = -1;
  (void)m;
}

static void md_realize(j_common_ptr cinfo)
{
  md_mem *m = md_mem_of(cinfo);
  md_virt *v;

  for (v = m->virts; v != NULL; v = v->next) {
    size_t length;
    void *map;

    if (v->owner != cinfo || v->map != NULL)
      continue;
    length = v->rows * v->rowbytes;
    if (length == 0 || length > (size_t)INTPTR_MAX) {
      md_mem_fail(cinfo, "a virtual array is too large to map");
      return;
    }
    if (m->use_files) {
      char template[] = "/tmp/multidrop-coef-XXXXXX";
      int fd = mkstemp(template);
      if (fd < 0) {
        md_mem_fail(cinfo, "cannot create the coefficient backing file");
        return;
      }
      /* Unlinked at once: the file lives as long as the mapping does, and a
       * crashed process leaves nothing behind. */
      if (ftruncate(fd, (off_t)length) != 0) {
        close(fd);
        unlink(template);
        md_mem_fail(cinfo, "cannot size the coefficient backing file");
        return;
      }
      map = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (map == MAP_FAILED) {
        close(fd);
        unlink(template);
        md_mem_fail(cinfo, "cannot map the coefficient backing file");
        return;
      }
      unlink(template);
      v->fd = fd;
    } else {
      map = mmap(NULL, length, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (map == MAP_FAILED) {
        md_mem_fail(cinfo, "cannot map the coefficient array");
        return;
      }
    }
    v->map = (unsigned char *)map;
    v->maplen = length;
    v->frontier = 0;
    v->trimmed = 0;
    m->mapped_bytes += (long long)length;
  }
}

/* Release the rows behind the cursor so the kernel can take the pages back.
 * Safe on a shared file mapping: dirty pages go to the file first. */
/*
 * Give back the pages of the rows behind the access frontier.
 *
 * Only a file-backed mapping can be trimmed: MADV_DONTNEED on a shared mapping
 * writes the dirty pages back and re-reads them on the next touch, so a row the
 * caller comes back to is still its own data, only slower.  On an anonymous
 * mapping the same call would hand back zeroed pages, which is data loss, so the
 * window is ignored there and "memory" only buys random access.
 *
 * madvise wants a page-aligned range, and rowbytes is a multiple of 128 rather
 * than of the page size, so both ends are rounded inwards.
 */
static void md_trim(md_mem *m, md_virt *v)
{
  JDIMENSION keep_rows, target;
  size_t page = (size_t)sysconf(_SC_PAGESIZE);
  size_t from, to, from_aligned, to_aligned;

  if (!m->use_files || m->window_bytes <= 0 || v->map == NULL || page == 0)
    return;
  keep_rows = (JDIMENSION)((size_t)m->window_bytes / v->rowbytes);
  if (v->frontier <= keep_rows)
    return;
  target = v->frontier - keep_rows;
  if (target <= v->trimmed)
    return;
  from = (size_t)v->trimmed * v->rowbytes;
  to = (size_t)target * v->rowbytes;
  from_aligned = ((from + page - 1) / page) * page;
  to_aligned = (to / page) * page;
  if (to_aligned > from_aligned) {
    if (madvise(v->map + from_aligned, to_aligned - from_aligned, MADV_DONTNEED) == 0)
      m->released_bytes += (long long)(to_aligned - from_aligned);
    /* A failure is not fatal: it only means the peak stays larger than asked. */
  }
  /* Rows behind the frontier count as released either way: they are only ever a
   * page fault away, never lost. */
  v->trimmed = target;
}

static void **md_access(j_common_ptr cinfo, md_virt *v, JDIMENSION start_row,
                        JDIMENSION num_rows, int is_barray)
{
  md_mem *m = md_mem_of(cinfo);
  JDIMENSION i;

  if (v->map == NULL) {
    md_mem_fail(cinfo, "a virtual array was used before realize_virt_arrays");
    return NULL;
  }
  if (start_row + num_rows > v->rows) {
    md_mem_fail(cinfo, "a virtual array window runs past the array");
    return NULL;
  }
  if (num_rows > v->rowptr_cap) {
    if (v->rowptrs != NULL)
      free(v->rowptrs);
    v->rowptrs = (void **)malloc((size_t)num_rows * sizeof(void *));
    if (v->rowptrs == NULL) {
      v->rowptr_cap = 0;
      md_mem_fail(cinfo, "out of memory for a row pointer array");
      return NULL;
    }
    v->rowptr_cap = num_rows;
  }
  for (i = 0; i < num_rows; i++)
    v->rowptrs[i] = v->map + (size_t)(start_row + i) * v->rowbytes;
  /*
   * A backwards access starts a new sweep.  Filling the canvas and encoding it
   * are two sweeps over the same array: the pages the first sweep released are
   * faulted back in by the second, and a release frontier that only moves
   * forward would leave them all resident, which is the whole point of the
   * window.  Going back therefore rewinds the frontier and the release point.
   * Tiles pasted in scan order keep one sweep; a scattered order restarts them
   * and pays the page faults again, correct but slower.
   */
  if (v->frontier != 0 && start_row + num_rows < v->frontier) {
    v->frontier = start_row + num_rows;
    v->trimmed = 0;
  } else if (start_row + num_rows > v->frontier) {
    v->frontier = start_row + num_rows;
  }
  md_trim(m, v);
  return v->rowptrs;
}

static JSAMPARRAY md_access_virt_sarray(j_common_ptr cinfo, jvirt_sarray_ptr ptr,
                                        JDIMENSION start_row,
                                        JDIMENSION num_rows, boolean writable)
{
  md_virt *v = md_find_virt(cinfo, (void *)ptr);

  if (v == NULL) {
    md_mem_fail(cinfo, "a virtual array was used through the wrong object");
    return NULL;
  }
  (void)writable;
  return (JSAMPARRAY)md_access(cinfo, v, start_row, num_rows, 0);
}

static JBLOCKARRAY md_access_virt_barray(j_common_ptr cinfo, jvirt_barray_ptr ptr,
                                         JDIMENSION start_row,
                                         JDIMENSION num_rows, boolean writable)
{
  md_virt *v = md_find_virt(cinfo, (void *)ptr);

  if (v == NULL) {
    md_mem_fail(cinfo, "a virtual array was used through the wrong object");
    return NULL;
  }
  (void)writable;
  return (JBLOCKARRAY)md_access(cinfo, v, start_row, num_rows, 1);
}

/* -- teardown -------------------------------------------------------------- */

static void md_free_pool(j_common_ptr cinfo, int pool_id)
{
  md_mem *m = md_mem_of(cinfo);
  md_chunk *chunk;
  md_large *large;
  md_virt *v, *next;

  if (pool_id < 0 || pool_id >= MD_POOL_COUNT)
    return;
  /* The standard manager drops the virtual arrays of a freed pool too, and
   * jpeg_finish_compress frees JPOOL_IMAGE: matching that is what closes the
   * backing files.  Their control blocks are bump-allocated out of this very
   * pool (md_request_virt), so they must be released while the chunks are
   * still alive: freeing the chunks first and walking afterwards reads
   * v->next, v->pool_id, v->map and v->fd out of memory that free() may have
   * already recycled, and md_virt_release writes to v->map and v->fd as well.
   * md_self_destruct below keeps the same order for the same reason. */
  for (v = m->virts; v != NULL; v = next) {
    next = v->next;
    if (v->pool_id == pool_id)
      md_virt_release(m, v);
  }
  chunk = m->chunks[pool_id];
  while (chunk != NULL) {
    md_chunk *next = chunk->next;
    free(chunk->base);
    free(chunk);
    chunk = next;
  }
  m->chunks[pool_id] = NULL;
  large = m->larges[pool_id];
  while (large != NULL) {
    md_large *next = large->next;
    free(large->ptr);
    free(large);
    large = next;
  }
  m->larges[pool_id] = NULL;
}

static void md_self_destruct(j_common_ptr cinfo)
{
  md_mem *m = md_mem_of(cinfo);
  md_virt *v, *next;
  int pool_id;

  for (v = m->virts; v != NULL; v = next) {
    next = v->next;
    md_virt_release(m, v);
  }
  m->virts = NULL;
  for (pool_id = 0; pool_id < MD_POOL_COUNT; pool_id++) {
    md_chunk *chunk = m->chunks[pool_id];
    while (chunk != NULL) {
      md_chunk *next = chunk->next;
      free(chunk->base);
      free(chunk);
      chunk = next;
    }
    m->chunks[pool_id] = NULL;
    {
      md_large *large = m->larges[pool_id];
      while (large != NULL) {
        md_large *next = large->next;
        free(large->ptr);
        free(large);
        large = next;
      }
      m->larges[pool_id] = NULL;
    }
  }
  m->mapped_bytes = 0;
  m->released_bytes = 0;
}

/* -- installation ---------------------------------------------------------- */

/* Fill an embedded manager and point one JPEG object at it.  jpeg_create_* has
 * already run, so nothing has been allocated through the standard manager yet. */
/* Fill the function pointers and the two knobs, leaving any live pool and
 * mapping alone: the compressor of a canvas attaches to the manager that
 * already owns the canvas arrays. */
static void md_mem_setup(md_mem *m, int use_files, long window_bytes)
{
  m->use_files = use_files ? 1 : 0;
  m->window_bytes = window_bytes;
  m->pub.max_memory_to_use = 0;
  m->pub.max_alloc_chunk = 0;
  m->pub.alloc_small = md_alloc_small;
  m->pub.alloc_large = md_alloc_large;
  m->pub.alloc_sarray = md_alloc_sarray;
  m->pub.alloc_barray = md_alloc_barray;
  m->pub.request_virt_sarray = md_request_virt_sarray;
  m->pub.request_virt_barray = md_request_virt_barray;
  m->pub.realize_virt_arrays = md_realize;
  m->pub.access_virt_sarray = md_access_virt_sarray;
  m->pub.access_virt_barray = md_access_virt_barray;
  m->pub.free_pool = md_free_pool;
  m->pub.self_destruct = md_self_destruct;
}

