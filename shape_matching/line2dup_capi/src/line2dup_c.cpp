// C API (include/line2dup_c.h) over l2d::ShapeModel. No C++ exception crosses
// this boundary: every entry point catches and turns errors into status codes.
#include "line2dup_c.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <system_error>

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>

#include "shape_model.h"

struct l2d_model
{
    std::unique_ptr<l2d::ShapeModel> m;
    mutable std::shared_mutex lock;  // find/draw/preview/save: shared; train/remove: exclusive
};

struct l2d_result
{
    std::vector<l2d_pose> poses;
};

struct l2d_bitmap
{
    cv::Mat mat;
};

namespace
{

thread_local std::string g_error;

using Shared = std::shared_lock<std::shared_mutex>;
using Exclusive = std::unique_lock<std::shared_mutex>;

int32_t fail(int32_t code, const char *msg)
{
    g_error = msg ? msg : "";
    return code;
}

template <class F>
int32_t guard(F &&f) noexcept
{
    try
    {
        return f();
    }
    catch (const l2d::ArgumentError &e) { return fail(L2D_ERR_ARGUMENT, e.what()); }
    catch (const l2d::FileError &e) { return fail(L2D_ERR_FILE, e.what()); }
    catch (const l2d::FormatError &e) { return fail(L2D_ERR_FORMAT, e.what()); }
    catch (const l2d::NoFeaturesError &e) { return fail(L2D_ERR_NO_FEATURES, e.what()); }
    catch (const cv::Exception &e) { return fail(L2D_ERR_OPENCV, e.what()); }
    catch (const std::system_error &e) { return fail(L2D_ERR_FILE, e.what()); }  // filesystem
    catch (const std::bad_alloc &) { return fail(L2D_ERR_INTERNAL, "out of memory"); }
    catch (const std::exception &e) { return fail(L2D_ERR_INTERNAL, e.what()); }
    catch (...) { return fail(L2D_ERR_INTERNAL, "unknown error"); }
}

void require(bool ok, const char *what)
{
    if (!ok)
        throw l2d::ArgumentError(what);
}

l2d::ShapeModel &model_of(l2d_model *m)
{
    require(m && m->m, "model is NULL");
    return *m->m;
}

std::string str(const char *s, const char *what)
{
    require(s != nullptr, what);
    return s;
}

/// cv::Mat header over caller memory (no copy). Empty when img is NULL and allowed.
cv::Mat as_mat(const l2d_image *img, const char *name, bool allow_null)
{
    const std::string n(name);
    if (!img)
    {
        require(allow_null, (n + " is NULL").c_str());
        return cv::Mat();
    }
    require(img->data != nullptr, (n + ": data is NULL").c_str());
    require(img->width > 0 && img->height > 0, (n + ": width and height must be > 0").c_str());
    require(img->channels == 1 || img->channels == 3 || img->channels == 4,
            (n + ": channels must be 1, 3 or 4").c_str());
    const int64_t row = int64_t(img->width) * img->channels;
    const int64_t stride = img->stride ? img->stride : row;
    require(stride >= row, (n + ": stride is smaller than width * channels").c_str());
    require(img->width <= (1 << 20) && img->height <= (1 << 20), (n + " is too large").c_str());
    return cv::Mat(img->height, img->width, CV_8UC(img->channels), const_cast<uint8_t *>(img->data), size_t(stride));
}

void to_c(const l2d::Pose &p, l2d_pose &out)
{
    out.class_index = p.class_index;
    out.template_id = p.template_id;
    out.score = p.score;
    out.x = p.x;
    out.y = p.y;
    out.angle = p.angle;
    out.scale = p.scale;
    out.width = p.width;
    out.height = p.height;
    p.corners(out.corners);
}

int32_t new_bitmap(cv::Mat mat, l2d_bitmap **out)
{
    if (!mat.isContinuous())
        mat = mat.clone();
    *out = new l2d_bitmap{std::move(mat)};
    return L2D_OK;
}

}  // namespace

extern "C" {

// ------------------------------------------------------------------------ library

int32_t L2D_CALL l2d_api_version(void) { return L2D_API_VERSION; }

const char *L2D_CALL l2d_version(void) { return "0.1.0 (OpenCV " CV_VERSION ")"; }

const char *L2D_CALL l2d_last_error(void) { return g_error.c_str(); }

void L2D_CALL l2d_set_num_threads(int32_t n)
{
    try
    {
        cv::setNumThreads(n);
    }
    catch (...)
    {
    }
}

int32_t L2D_CALL l2d_get_num_threads(void) { return cv::getNumThreads(); }

int32_t L2D_CALL l2d_struct_sizes(int32_t *sizes, int32_t count)
{
    const int32_t all[] = {int32_t(sizeof(l2d_image)), int32_t(sizeof(l2d_train_params)),
                           int32_t(sizeof(l2d_train_info)), int32_t(sizeof(l2d_find_params)),
                           int32_t(sizeof(l2d_pose))};
    int32_t n = 0;
    for (; sizes && n < count && n < int32_t(sizeof(all) / sizeof(all[0])); ++n)
        sizes[n] = all[n];
    return n;
}

void L2D_CALL l2d_train_params_default(l2d_train_params *p)
{
    if (!p)
        return;
    std::memset(p, 0, sizeof(*p));
    p->angle_first = 0.0;
    p->angle_last = 360.0;
    p->angle_step = 1.0;
    p->scale_first = 1.0;
    p->scale_last = 1.0;
    p->scale_step = 0.05;
    p->num_features = 128;
    p->rotate_features = 1;
}

void L2D_CALL l2d_find_params_default(l2d_find_params *p)
{
    if (!p)
        return;
    std::memset(p, 0, sizeof(*p));
    p->threshold = 85.0;
    p->iou = 0.5;
}

// ------------------------------------------------------------------------ model

int32_t L2D_CALL l2d_model_create(const int32_t *T, int32_t num_T, double weak_threshold, double strong_threshold,
                                  int32_t gray, l2d_model **out)
{
    return guard([&] {
        require(out != nullptr, "out is NULL");
        *out = nullptr;
        std::vector<int> t{4, 8};
        if (T)
        {
            require(num_T >= 1, "num_T must be >= 1");
            t.assign(T, T + num_T);
        }
        auto m = std::make_unique<l2d_model>();
        m->m = std::make_unique<l2d::ShapeModel>(t, weak_threshold, strong_threshold, gray != 0);
        *out = m.release();
        return L2D_OK;
    });
}

int32_t L2D_CALL l2d_model_load(const char *folder, l2d_model **out)
{
    return guard([&] {
        require(out != nullptr, "out is NULL");
        *out = nullptr;
        auto m = std::make_unique<l2d_model>();
        m->m = l2d::ShapeModel::load(str(folder, "folder is NULL"));
        *out = m.release();
        return L2D_OK;
    });
}

int32_t L2D_CALL l2d_model_save(l2d_model *model, const char *folder)
{
    return guard([&] {
        l2d::ShapeModel &m = model_of(model);
        const std::string f = str(folder, "folder is NULL");
        Shared lk(model->lock);
        m.save(f);
        return L2D_OK;
    });
}

void L2D_CALL l2d_model_free(l2d_model *model) { delete model; }

int32_t L2D_CALL l2d_model_train(l2d_model *model, const char *class_id, const l2d_image *image,
                                 const l2d_image *mask, const l2d_train_params *params, l2d_train_info *info)
{
    return guard([&] {
        if (info)
            std::memset(info, 0, sizeof(*info));
        l2d::ShapeModel &m = model_of(model);
        const std::string id = str(class_id, "class_id is NULL");
        cv::Mat img = as_mat(image, "image", false);
        cv::Mat msk = as_mat(mask, "mask", true);
        l2d_train_params p;
        if (params)
            p = *params;
        else
            l2d_train_params_default(&p);
        const int roi[4] = {p.roi_x, p.roi_y, p.roi_width, p.roi_height};

        Exclusive lk(model->lock);
        l2d::TrainInfo r = m.train(id, img, msk, p.use_roi ? roi : nullptr, p.angle_first, p.angle_last,
                                   p.angle_step, p.scale_first, p.scale_last, p.scale_step, p.num_features,
                                   p.rotate_features != 0);
        if (info)
        {
            info->templates = r.templates;
            info->angles = r.angles;
            info->scales = r.scales;
            info->features = r.features;
            info->failed_scales = int32_t(r.failed_scales.size());
            info->seconds = r.seconds;
        }
        return L2D_OK;
    });
}

int32_t L2D_CALL l2d_model_remove_class(l2d_model *model, const char *class_id)
{
    return guard([&] {
        l2d::ShapeModel &m = model_of(model);
        const std::string id = str(class_id, "class_id is NULL");
        Exclusive lk(model->lock);
        return int32_t(m.remove(id) ? 1 : 0);
    });
}

int32_t L2D_CALL l2d_model_class_count(l2d_model *model)
{
    return guard([&] {
        l2d::ShapeModel &m = model_of(model);
        Shared lk(model->lock);
        return int32_t(m.classes().size());
    });
}

int32_t L2D_CALL l2d_model_class_name(l2d_model *model, int32_t class_index, char *buffer, int32_t size)
{
    return guard([&] {
        l2d::ShapeModel &m = model_of(model);
        require(size >= 0 && (buffer || size == 0), "buffer is NULL or size < 0");
        Shared lk(model->lock);
        require(class_index >= 0 && class_index < int32_t(m.classes().size()), "class_index out of range");
        const std::string &name = m.classes()[class_index].id;
        if (size > 0)
        {
            const size_t n = std::min(name.size(), size_t(size - 1));
            std::memcpy(buffer, name.data(), n);
            buffer[n] = '\0';
        }
        return int32_t(name.size() + 1);
    });
}

int32_t L2D_CALL l2d_model_class_index(l2d_model *model, const char *class_id)
{
    return guard([&] {
        l2d::ShapeModel &m = model_of(model);
        const std::string id = str(class_id, "class_id is NULL");
        Shared lk(model->lock);
        return int32_t(m.classIndex(id));
    });
}

int32_t L2D_CALL l2d_model_num_templates(l2d_model *model, int32_t class_index)
{
    return guard([&] {
        l2d::ShapeModel &m = model_of(model);
        Shared lk(model->lock);
        return int32_t(m.numTemplates(class_index));
    });
}

int32_t L2D_CALL l2d_model_template_info(l2d_model *model, int32_t class_index, int32_t template_id, double *angle,
                                         double *scale, int32_t *num_features)
{
    return guard([&] {
        l2d::ShapeModel &m = model_of(model);
        Shared lk(model->lock);
        const int32_t nf = m.numFeatures(class_index, template_id);  // validates both indices
        const auto &pose = m.classes()[class_index].poses[template_id];
        if (angle)
            *angle = pose.first;
        if (scale)
            *scale = pose.second;
        if (num_features)
            *num_features = nf;
        return L2D_OK;
    });
}

int32_t L2D_CALL l2d_model_settings(l2d_model *model, int32_t *T, int32_t T_capacity, int32_t *num_T,
                                    double *weak_threshold, double *strong_threshold, int32_t *gray)
{
    return guard([&] {
        l2d::ShapeModel &m = model_of(model);
        require(T_capacity >= 0 && (T || T_capacity == 0), "T is NULL or T_capacity < 0");
        Shared lk(model->lock);
        for (int32_t i = 0; i < T_capacity && i < int32_t(m.T().size()); ++i)
            T[i] = m.T()[i];
        if (num_T)
            *num_T = int32_t(m.T().size());
        if (weak_threshold)
            *weak_threshold = m.weakThreshold();
        if (strong_threshold)
            *strong_threshold = m.strongThreshold();
        if (gray)
            *gray = m.gray() ? 1 : 0;
        return L2D_OK;
    });
}

int32_t L2D_CALL l2d_model_find(l2d_model *model, const l2d_image *image, const l2d_image *mask,
                                const l2d_find_params *params, const int32_t *class_indices, int32_t num_classes,
                                l2d_result **out)
{
    return guard([&] {
        require(out != nullptr, "out is NULL");
        *out = nullptr;
        l2d::ShapeModel &m = model_of(model);
        cv::Mat img = as_mat(image, "image", false);
        cv::Mat msk = as_mat(mask, "mask", true);
        require(num_classes >= 0 && (class_indices || num_classes == 0), "class_indices is NULL or num_classes < 0");
        const std::vector<int> classes(class_indices, class_indices + num_classes);
        l2d_find_params p;
        if (params)
            p = *params;
        else
            l2d_find_params_default(&p);

        auto r = std::make_unique<l2d_result>();
        {
            Shared lk(model->lock);
            const std::vector<l2d::Pose> poses = m.find(img, p.threshold, classes, p.iou, p.max_results, p.pad, msk);
            r->poses.resize(poses.size());
            for (size_t i = 0; i < poses.size(); ++i)
                to_c(poses[i], r->poses[i]);
        }
        *out = r.release();
        return L2D_OK;
    });
}

int32_t L2D_CALL l2d_result_count(const l2d_result *result)
{
    return guard([&] {
        require(result != nullptr, "result is NULL");
        return int32_t(result->poses.size());
    });
}

int32_t L2D_CALL l2d_result_get(const l2d_result *result, int32_t index, l2d_pose *out)
{
    return guard([&] {
        require(result != nullptr && out != nullptr, "result or out is NULL");
        require(index >= 0 && index < int32_t(result->poses.size()), "index out of range");
        *out = result->poses[index];
        return L2D_OK;
    });
}

void L2D_CALL l2d_result_free(l2d_result *result) { delete result; }

// ------------------------------------------------------------------------ images

int32_t L2D_CALL l2d_bitmap_read(const char *path, int32_t mode, l2d_bitmap **out)
{
    return guard([&] {
        require(out != nullptr, "out is NULL");
        *out = nullptr;
        require(mode == 0 || mode == 1 || mode == -1, "mode must be 0 (gray), 1 (BGR) or -1 (unchanged)");
        const int flags = mode == 0 ? cv::IMREAD_GRAYSCALE : mode == 1 ? cv::IMREAD_COLOR : cv::IMREAD_UNCHANGED;
        return new_bitmap(l2d::read_image(str(path, "path is NULL"), flags), out);
    });
}

int32_t L2D_CALL l2d_bitmap_view(const l2d_bitmap *bitmap, l2d_image *out)
{
    return guard([&] {
        require(bitmap != nullptr && out != nullptr, "bitmap or out is NULL");
        out->data = bitmap->mat.data;
        out->width = bitmap->mat.cols;
        out->height = bitmap->mat.rows;
        out->stride = int32_t(bitmap->mat.step[0]);
        out->channels = bitmap->mat.channels();
        return L2D_OK;
    });
}

int32_t L2D_CALL l2d_bitmap_write(const char *path, const l2d_image *image)
{
    return guard([&] {
        const std::string p = str(path, "path is NULL");
        l2d::write_image(p, as_mat(image, "image", false));
        return L2D_OK;
    });
}

void L2D_CALL l2d_bitmap_free(l2d_bitmap *bitmap) { delete bitmap; }

int32_t L2D_CALL l2d_model_draw(l2d_model *model, const l2d_image *image, const l2d_pose *poses, int32_t count,
                                l2d_bitmap **out)
{
    return guard([&] {
        require(out != nullptr, "out is NULL");
        *out = nullptr;
        l2d::ShapeModel &m = model_of(model);
        cv::Mat img = as_mat(image, "image", false);
        require(count >= 0 && (poses || count == 0), "poses is NULL or count < 0");
        std::vector<l2d::Pose> ps(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i)
        {
            l2d::Pose &p = ps[i];
            p.class_index = poses[i].class_index;
            p.template_id = poses[i].template_id;
            p.score = poses[i].score;
            p.x = poses[i].x;
            p.y = poses[i].y;
            p.angle = poses[i].angle;
            p.scale = poses[i].scale;
            p.width = poses[i].width;
            p.height = poses[i].height;
        }
        Shared lk(model->lock);
        return new_bitmap(m.draw(img, ps), out);
    });
}

int32_t L2D_CALL l2d_model_preview(l2d_model *model, int32_t class_index, int32_t template_id, int32_t crop,
                                   l2d_bitmap **out)
{
    return guard([&] {
        require(out != nullptr, "out is NULL");
        *out = nullptr;
        l2d::ShapeModel &m = model_of(model);
        Shared lk(model->lock);
        return new_bitmap(m.preview(class_index, template_id, crop != 0), out);
    });
}

}  // extern "C"
