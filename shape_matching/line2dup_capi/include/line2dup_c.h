/* C API of the line2Dup shape-based matcher (line2dup_c.dll).
 *
 * Plain C types only, so it can be called from C#, C, Delphi, LabVIEW, Python ctypes...
 *   - objects are opaque handles: create / use / free
 *   - every function that can fail returns a status (L2D_OK = 0, < 0 = error);
 *     l2d_last_error() then gives the message (per thread)
 *   - strings (class names, paths) are UTF-8, NUL-terminated
 *   - images are 8-bit pixel buffers described by l2d_image (no copy is kept)
 *
 * Typical use:
 *     l2d_model *m;  l2d_train_params tp;  l2d_find_params fp;  l2d_result *r;
 *     l2d_model_create(NULL, 0, 30, 60, 0, &m);
 *     l2d_train_params_default(&tp);                 (angles 0..360, scale 1)
 *     l2d_model_train(m, "part", &template_img, NULL, &tp, NULL);
 *     l2d_find_params_default(&fp);                  (score >= 85)
 *     l2d_model_find(m, &image, NULL, &fp, NULL, 0, &r);
 *     for (i = 0; i < l2d_result_count(r); ++i) { l2d_pose p; l2d_result_get(r, i, &p); ... }
 *     l2d_result_free(r);  l2d_model_free(m);
 *
 * Models saved by l2d_model_save use the same folder format as the Python
 * line2dup.ShapeModel (model.json + <class>.yaml): either side can load them.
 *
 * Thread safety: one model can be searched (l2d_model_find, draw, preview,
 * save) from several threads at once; train / remove_class wait for those calls.
 */
#ifndef LINE2DUP_C_H
#define LINE2DUP_C_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(LINE2DUP_C_BUILD)
#    define L2D_API __declspec(dllexport)
#  else
#    define L2D_API __declspec(dllimport)
#  endif
#  define L2D_CALL __cdecl
#else
#  define L2D_API __attribute__((visibility("default")))
#  define L2D_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define L2D_API_VERSION 1

/* status codes */
#define L2D_OK              0
#define L2D_ERR_ARGUMENT   -1  /* invalid argument: null pointer, bad image, empty range, unknown class... */
#define L2D_ERR_FILE       -2  /* file or folder missing, cannot be read or written */
#define L2D_ERR_FORMAT     -3  /* not a valid model / image file */
#define L2D_ERR_NO_FEATURES -4 /* the template has too few features (too small, too little contrast) */
#define L2D_ERR_OPENCV     -5  /* error inside OpenCV / line2Dup */
#define L2D_ERR_INTERNAL   -6  /* anything else (out of memory...) */

/* An 8-bit image in caller memory. Pixel (x, y) channel c is at
 * data[y * stride + x * channels + c]. Channel order BGR / RGB does not matter
 * for matching (the strongest gradient of the channels is used), except for
 * gray models, which convert with BGR weights. */
typedef struct l2d_image {
    const uint8_t *data;
    int32_t width;
    int32_t height;
    int32_t stride;    /* bytes per row; 0 = width * channels */
    int32_t channels;  /* 1 = gray, 3 = BGR, 4 = BGRA (training: alpha 0 = background) */
} l2d_image;

typedef struct l2d_train_params {
    int32_t use_roi;              /* 1: train only the rectangle below of the template image */
    int32_t roi_x, roi_y, roi_width, roi_height;
    double angle_first;           /* degrees, counter-clockwise. first == last: one angle */
    double angle_last;            /* (0, 360) = full turn (360 itself is skipped) */
    double angle_step;
    double scale_first;           /* first == last: one scale */
    double scale_last;
    double scale_step;
    int32_t num_features;         /* features per template at scale 1 */
    int32_t rotate_features;      /* 1: rotate the features of the first angle (fast);
                                     0: extract them again from every rotated image */
} l2d_train_params;

typedef struct l2d_train_info {
    int32_t templates;      /* templates created (angles x scales, minus failures) */
    int32_t angles;
    int32_t scales;
    int32_t features;       /* features of the first template */
    int32_t failed_scales;  /* scales skipped for lack of features (too small) */
    double seconds;
} l2d_train_info;

typedef struct l2d_find_params {
    double threshold;     /* minimum score 0..100 */
    double iou;           /* overlap above which weaker results of the same object are dropped; >= 1 keeps all */
    int32_t max_results;  /* 0 = no limit */
    int32_t pad;          /* extra border (pixels) to find objects cut by the image edge */
} l2d_find_params;

/* One object found. (x, y) is where the center of the template (or of its ROI)
 * lies in the image; corners are the template rectangle mapped into the image. */
typedef struct l2d_pose {
    int32_t class_index;  /* see l2d_model_class_name */
    int32_t template_id;
    double score;         /* 0..100 */
    double x;
    double y;
    double angle;         /* degrees, counter-clockwise on screen, relative to the template */
    double scale;         /* relative to the template */
    int32_t width;        /* template (ROI) size before scaling */
    int32_t height;
    double corners[8];    /* x0, y0, x1, y1, x2, y2, x3, y3: template corners (0,0) (w,0) (w,h) (0,h) */
} l2d_pose;

typedef struct l2d_model l2d_model;    /* templates of one or more classes */
typedef struct l2d_result l2d_result;  /* poses returned by l2d_model_find */
typedef struct l2d_bitmap l2d_bitmap;  /* an image owned by the library */

/* ---- library ---------------------------------------------------------------- */
L2D_API int32_t L2D_CALL l2d_api_version(void);            /* L2D_API_VERSION of the DLL */
L2D_API const char *L2D_CALL l2d_version(void);            /* e.g. "0.1.0 (OpenCV 4.11.0)" */
L2D_API const char *L2D_CALL l2d_last_error(void);         /* message of this thread's last error, "" if none */
L2D_API void L2D_CALL l2d_set_num_threads(int32_t n);      /* threads used by find/train; <= 0 = default */
L2D_API int32_t L2D_CALL l2d_get_num_threads(void);
/* sizeof of l2d_image, l2d_train_params, l2d_train_info, l2d_find_params, l2d_pose
 * (in that order) for binding checks. Returns how many were written. */
L2D_API int32_t L2D_CALL l2d_struct_sizes(int32_t *sizes, int32_t count);

L2D_API void L2D_CALL l2d_train_params_default(l2d_train_params *params);
L2D_API void L2D_CALL l2d_find_params_default(l2d_find_params *params);

/* ---- model ------------------------------------------------------------------ */
/* T: pyramid steps (NULL = {4, 8}); gradients below weak_threshold are ignored,
 * features are picked among those above strong_threshold (defaults 30, 60).
 * gray != 0: templates and searched images are converted to grayscale. */
L2D_API int32_t L2D_CALL l2d_model_create(const int32_t *T, int32_t num_T, double weak_threshold,
                                          double strong_threshold, int32_t gray, l2d_model **out);
L2D_API int32_t L2D_CALL l2d_model_load(const char *folder, l2d_model **out);
L2D_API int32_t L2D_CALL l2d_model_save(l2d_model *model, const char *folder);
L2D_API void L2D_CALL l2d_model_free(l2d_model *model);  /* NULL is fine */

/* Create the templates of class_id (replaces a class of that name; if training
 * fails the old class is gone too). mask: optional, same size as image,
 * nonzero = object (1, 3 or 4 channels). info: optional. */
L2D_API int32_t L2D_CALL l2d_model_train(l2d_model *model, const char *class_id, const l2d_image *image,
                                         const l2d_image *mask, const l2d_train_params *params,
                                         l2d_train_info *info);
/* 1 = removed, 0 = no such class, < 0 = error. Class indices after it shift down by one. */
L2D_API int32_t L2D_CALL l2d_model_remove_class(l2d_model *model, const char *class_id);
L2D_API int32_t L2D_CALL l2d_model_class_count(l2d_model *model);
/* Copies the UTF-8 name (NUL-terminated, truncated to size) into buffer (may be
 * NULL when size is 0). Returns the bytes needed including the NUL, or < 0. */
L2D_API int32_t L2D_CALL l2d_model_class_name(l2d_model *model, int32_t class_index, char *buffer, int32_t size);
L2D_API int32_t L2D_CALL l2d_model_class_index(l2d_model *model, const char *class_id);  /* -1 = none */
L2D_API int32_t L2D_CALL l2d_model_num_templates(l2d_model *model, int32_t class_index);
/* Pose (angle, scale) a template was made for and its number of features; pointers may be NULL. */
L2D_API int32_t L2D_CALL l2d_model_template_info(l2d_model *model, int32_t class_index, int32_t template_id,
                                                 double *angle, double *scale, int32_t *num_features);
/* T (up to T_capacity values), number of levels, thresholds and gray flag; any pointer may be NULL. */
L2D_API int32_t L2D_CALL l2d_model_settings(l2d_model *model, int32_t *T, int32_t T_capacity, int32_t *num_T,
                                            double *weak_threshold, double *strong_threshold, int32_t *gray);

/* Search image (mask: optional 1-channel, same size, search only where nonzero).
 * class_indices: the classes to look for (NULL / 0 = all). Results: best first. */
L2D_API int32_t L2D_CALL l2d_model_find(l2d_model *model, const l2d_image *image, const l2d_image *mask,
                                        const l2d_find_params *params, const int32_t *class_indices,
                                        int32_t num_classes, l2d_result **out);
L2D_API int32_t L2D_CALL l2d_result_count(const l2d_result *result);
L2D_API int32_t L2D_CALL l2d_result_get(const l2d_result *result, int32_t index, l2d_pose *out);
L2D_API void L2D_CALL l2d_result_free(l2d_result *result);  /* NULL is fine */

/* ---- images (OpenCV inside the DLL; handy when the caller has no image library) ---- */
/* mode: 0 = gray, 1 = BGR, -1 = as stored (alpha kept; 16-bit is reduced to 8-bit).
 * Paths are UTF-8; the format follows the extension (.png .jpg .bmp .tif ...). */
L2D_API int32_t L2D_CALL l2d_bitmap_read(const char *path, int32_t mode, l2d_bitmap **out);
L2D_API int32_t L2D_CALL l2d_bitmap_view(const l2d_bitmap *bitmap, l2d_image *out);  /* valid until freed */
L2D_API int32_t L2D_CALL l2d_bitmap_write(const char *path, const l2d_image *image);
L2D_API void L2D_CALL l2d_bitmap_free(l2d_bitmap *bitmap);  /* NULL is fine */

/* BGR copy of image with the poses drawn (features, rectangle, center, label). */
L2D_API int32_t L2D_CALL l2d_model_draw(l2d_model *model, const l2d_image *image, const l2d_pose *poses,
                                        int32_t count, l2d_bitmap **out);
/* Training image of one template with its features (red) and rectangle (green);
 * crop != 0 keeps only the area around the rectangle. */
L2D_API int32_t L2D_CALL l2d_model_preview(l2d_model *model, int32_t class_index, int32_t template_id,
                                           int32_t crop, l2d_bitmap **out);

#ifdef __cplusplus
}
#endif

#endif /* LINE2DUP_C_H */
