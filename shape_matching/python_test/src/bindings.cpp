// Python bindings for the line2Dup shape-based matcher (../shape_based_matching).
//
// Images are uint8 numpy arrays: (H, W) gray or (H, W, C) with C = 1..4
// (BGR or RGB, the matcher picks the strongest channel per pixel, so the order
// does not matter). Masks are uint8 (H, W), nonzero = inside.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <sstream>

#include "line2Dup.h"

namespace py = pybind11;
using line2Dup::Feature;
using line2Dup::Match;
using line2Dup::Template;
using shape_based_matching::shapeInfo_producer;

namespace
{

// ---------------------------------------------------------------------------
// numpy <-> cv::Mat

/// A cv::Mat header over a C-contiguous uint8 numpy array, which `keep` keeps alive.
struct MatView
{
    py::object keep;
    cv::Mat mat;
};

MatView as_mat(const py::object &obj, const char *name, bool allow_none, bool single_channel)
{
    MatView v;
    if (obj.is_none())
    {
        if (!allow_none)
            throw py::type_error(std::string(name) + " must not be None");
        return v;
    }
    py::array a = py::array::ensure(obj);
    if (!a)
        throw py::type_error(std::string(name) + " must be a numpy array");
    if (!py::isinstance<py::array_t<uint8_t>>(a))
        throw py::type_error(std::string(name) + " must have dtype uint8, got " +
                             std::string(py::str(a.dtype())));

    // copies only when the array is not C-contiguous (e.g. a slice)
    auto c = py::array_t<uint8_t, py::array::c_style>::ensure(a);
    if (!c)
        throw py::value_error(std::string(name) + ": cannot make a contiguous uint8 array");

    int channels = 0;
    if (c.ndim() == 2)
        channels = 1;
    else if (c.ndim() == 3 && (!single_channel || c.shape(2) == 1))
        channels = int(c.shape(2));
    if (channels < 1 || channels > 4)
    {
        std::ostringstream msg;
        msg << name << " must have shape " << (single_channel ? "(H, W)" : "(H, W) or (H, W, C) with C <= 4")
            << ", got (";
        for (py::ssize_t i = 0; i < c.ndim(); ++i)
            msg << (i ? ", " : "") << c.shape(i);
        msg << ")";
        throw py::value_error(msg.str());
    }
    if (c.shape(0) == 0 || c.shape(1) == 0)
        throw py::value_error(std::string(name) + " is empty");
    if (c.shape(0) > INT_MAX / 8 || c.shape(1) > INT_MAX / 8)
        throw py::value_error(std::string(name) + " is too large");

    // line2Dup never writes into its inputs, so read-only arrays are fine
    v.mat = cv::Mat(int(c.shape(0)), int(c.shape(1)), CV_8UC(channels), const_cast<uint8_t *>(c.data()));
    v.keep = c;
    return v;
}

void check_mask(const MatView &mask, const MatView &image)
{
    if (!mask.mat.empty() && mask.mat.size() != image.mat.size())
        throw py::value_error("mask must have the same height and width as the image");
}

py::array to_array(const cv::Mat &m)
{
    CV_Assert(m.depth() == CV_8U);
    std::vector<py::ssize_t> shape{m.rows, m.cols};
    if (m.channels() > 1)
        shape.push_back(m.channels());
    py::array_t<uint8_t> out(shape);
    uint8_t *dst = out.mutable_data();
    const size_t row_bytes = size_t(m.cols) * m.elemSize();
    for (int r = 0; r < m.rows; ++r)
        std::memcpy(dst + r * row_bytes, m.ptr(r), row_bytes);
    return out;
}

// ---------------------------------------------------------------------------
// misc helpers

/// str or os.PathLike -> std::string
std::string to_path(const py::object &path)
{
    return py::module_::import("os").attr("fspath")(path).cast<std::string>();
}

/// FileStorage logs an error and returns an empty node for a missing file.
void require_readable(const std::string &path)
{
    if (!std::ifstream(path).good())
    {
        py::set_error(PyExc_FileNotFoundError, ("cannot open " + path).c_str());
        throw py::error_already_set();
    }
}

/// readClasses/writeClasses pass the format to printf with the class id:
/// accept exactly one "%s" (and "%%") so a stray '%' cannot crash.
void check_class_format(const std::string &f)
{
    int n_s = 0;
    for (size_t i = 0; i < f.size(); ++i)
    {
        if (f[i] != '%')
            continue;
        if (i + 1 < f.size() && (f[i + 1] == '%' || f[i + 1] == 's'))
        {
            n_s += f[i + 1] == 's';
            ++i;
            continue;
        }
        throw py::value_error("format may only contain '%s' (and '%%'): " + f);
    }
    if (n_s != 1)
        throw py::value_error("format must contain exactly one '%s' (replaced by the class id): " + f);
}

/// None, a single class id, or a list of class ids
std::vector<std::string> to_class_ids(const py::object &obj)
{
    if (obj.is_none())
        return {};
    if (py::isinstance<py::str>(obj))
        return {obj.cast<std::string>()};
    return obj.cast<std::vector<std::string>>();
}

std::string float_str(float v)
{
    std::ostringstream s;
    s << v;
    return s.str();
}

// ---------------------------------------------------------------------------
// Detector with a reader/writer lock

/// match() may run in several Python threads at once (the GIL is released and
/// the detector keeps one workspace per concurrent call). Training and loading
/// modify the template list, so they take the lock exclusively.
/// Rule: the lock is never held while (re)acquiring the GIL.
class PyDetector : public line2Dup::Detector
{
public:
    using line2Dup::Detector::Detector;
    mutable std::shared_mutex lock;

    bool hasClass(const std::string &class_id) const { return class_templates.count(class_id) > 0; }
    bool removeClass(const std::string &class_id) { return class_templates.erase(class_id) > 0; }

    int requiredMultiple() const
    {
        int m = 1;
        for (int l = 0; l < pyramid_levels; ++l)
            m = std::max(m, T_at_level[l] << l);
        return m;
    }
};
using ReadLock = std::shared_lock<std::shared_mutex>;
using WriteLock = std::unique_lock<std::shared_mutex>;

std::vector<int> detector_T(const PyDetector &d)
{
    std::vector<int> T;
    for (int l = 0; l < d.pyramidLevels(); ++l)
        T.push_back(d.getT(l));
    return T;
}

} // namespace

PYBIND11_MODULE(_line2dup, m)
{
    m.doc() = "line2Dup shape-based matching (LINE-MOD style gradient orientation templates)";
    m.attr("__version__") = "0.1.0";
    m.attr("opencv_version") = CV_VERSION;

    py::register_exception<cv::Exception>(m, "Error", PyExc_RuntimeError);

    m.def("set_num_threads", &cv::setNumThreads, py::arg("n"),
          "Threads used by match() and training (OpenCV's thread pool of this module; "
          "cv2.setNumThreads does not affect it). n <= 0 restores the default.");
    m.def("get_num_threads", &cv::getNumThreads);

    // --- Feature / Template / Match -------------------------------------------------
    py::class_<Feature>(m, "Feature")
        .def_readonly("x", &Feature::x)
        .def_readonly("y", &Feature::y)
        .def_readonly("label", &Feature::label, "quantized orientation, 0..7")
        .def_readonly("theta", &Feature::theta, "gradient orientation in degrees")
        .def("__repr__", [](const Feature &f) {
            return "Feature(x=" + std::to_string(f.x) + ", y=" + std::to_string(f.y) +
                   ", label=" + std::to_string(f.label) + ", theta=" + float_str(f.theta) + ")";
        });

    py::class_<Template>(m, "Template")
        .def_readonly("width", &Template::width)
        .def_readonly("height", &Template::height)
        .def_readonly("tl_x", &Template::tl_x, "top-left corner of the cropped template in the training image")
        .def_readonly("tl_y", &Template::tl_y)
        .def_readonly("pyramid_level", &Template::pyramid_level)
        .def_readonly("features", &Template::features,
                      "features relative to the template's top-left corner (a copy)")
        .def_property_readonly("xy", [](const Template &t) {
            py::array_t<int32_t> xy({py::ssize_t(t.features.size()), py::ssize_t(2)});
            auto r = xy.mutable_unchecked<2>();
            for (size_t i = 0; i < t.features.size(); ++i)
            {
                r(i, 0) = t.features[i].x;
                r(i, 1) = t.features[i].y;
            }
            return xy;
        }, "feature positions as an (N, 2) int32 array [x, y], relative to the top-left corner")
        .def("__repr__", [](const Template &t) {
            return "Template(level=" + std::to_string(t.pyramid_level) + ", size=" + std::to_string(t.width) +
                   "x" + std::to_string(t.height) + ", tl=(" + std::to_string(t.tl_x) + ", " +
                   std::to_string(t.tl_y) + "), features=" + std::to_string(t.features.size()) + ")";
        });

    py::class_<Match>(m, "Match")
        .def_readonly("x", &Match::x, "top-left x of the matched template (level 0)")
        .def_readonly("y", &Match::y)
        .def_readonly("similarity", &Match::similarity, "score in percent, 100 is a perfect match")
        .def_readonly("class_id", &Match::class_id)
        .def_readonly("template_id", &Match::template_id)
        .def("__repr__", [](const Match &mt) {
            return "Match(x=" + std::to_string(mt.x) + ", y=" + std::to_string(mt.y) +
                   ", similarity=" + float_str(mt.similarity) + ", class_id='" + mt.class_id +
                   "', template_id=" + std::to_string(mt.template_id) + ")";
        });

    // --- Detector --------------------------------------------------------------------
    py::class_<PyDetector>(m, "Detector")
        .def(py::init([](int num_features, std::vector<int> T, float weak_threshold, float strong_threshold) {
                 if (num_features < 1)
                     throw py::value_error("num_features must be >= 1");
                 return new PyDetector(num_features, T, weak_threshold, strong_threshold);
             }),
             py::arg("num_features") = 63, py::arg("T") = std::vector<int>{4, 8},
             py::arg("weak_threshold") = 30.0f, py::arg("strong_threshold") = 60.0f,
             "num_features: features per template. T: spreading step per pyramid level "
             "(len(T) = number of levels). Gradients below weak_threshold are ignored; "
             "features are picked among gradients above strong_threshold.")

        .def_property_readonly("T", &detector_T)
        .def_property_readonly("pyramid_levels", &PyDetector::pyramidLevels)
        .def_property_readonly("required_multiple", &PyDetector::requiredMultiple,
                               "match() needs width and height to be multiples of this")
        .def_property_readonly("num_features", [](const PyDetector &d) { return int(d.getModalities()->num_features); })
        .def_property_readonly("weak_threshold", [](const PyDetector &d) { return d.getModalities()->weak_threshold; })
        .def_property_readonly("strong_threshold", [](const PyDetector &d) { return d.getModalities()->strong_threshold; })

        .def("add_template",
             [](PyDetector &d, const py::object &image, const std::string &class_id, const py::object &mask,
                int num_features) {
                 MatView img = as_mat(image, "image", false, false);
                 MatView msk = as_mat(mask, "mask", true, true);
                 check_mask(msk, img);
                 py::gil_scoped_release nogil;
                 WriteLock lk(d.lock);
                 return d.addTemplate(img.mat, class_id, msk.mat, num_features);
             },
             py::arg("image"), py::arg("class_id"), py::arg("mask") = py::none(), py::arg("num_features") = 0,
             "Extract a template from `image` (optionally restricted to `mask`) and add it to `class_id`. "
             "num_features=0 uses the detector's value. Returns the template id, or -1 when not enough "
             "features were found.")

        .def("add_template_rotate",
             [](PyDetector &d, const std::string &class_id, int zero_id, float theta, std::pair<float, float> center) {
                 WriteLock lk(d.lock);
                 return d.addTemplate_rotate(class_id, zero_id, theta, cv::Point2f(center.first, center.second));
             },
             py::arg("class_id"), py::arg("zero_id"), py::arg("theta"), py::arg("center"),
             "Add template `zero_id` rotated by `theta` degrees (counter-clockwise, as "
             "cv2.getRotationMatrix2D) around `center` (x, y) of its training image. "
             "Much faster than add_template on a rotated image. Returns the new template id.")

        .def("match",
             [](const PyDetector &d, const py::object &image, float threshold, const py::object &class_ids,
                const py::object &mask) {
                 MatView img = as_mat(image, "image", false, false);
                 MatView msk = as_mat(mask, "mask", true, true);
                 check_mask(msk, img);
                 std::vector<std::string> ids = to_class_ids(class_ids);
                 std::vector<Match> matches;
                 {
                     py::gil_scoped_release nogil;
                     ReadLock lk(d.lock);
                     matches = d.match(img.mat, threshold, ids, msk.mat);
                 }
                 return matches;
             },
             py::arg("image"), py::arg("threshold"), py::arg("class_ids") = py::none(), py::arg("mask") = py::none(),
             "Find all template positions with similarity >= threshold (0..100). Width and height of "
             "`image` must be multiples of `required_multiple` (see line2dup.pad_to_multiple). "
             "class_ids: None (all), a class id or a list. Returns matches sorted by decreasing "
             "similarity. Overlapping matches of different templates are all returned: use "
             "line2dup.nms_matches to keep one per object. Safe to call from several threads.")

        .def("get_templates",
             [](const PyDetector &d, const std::string &class_id, int template_id) {
                 ReadLock lk(d.lock);
                 if (template_id < 0 || template_id >= d.numTemplates(class_id))
                     throw py::index_error("class '" + class_id + "' has no template " + std::to_string(template_id));
                 return d.getTemplates(class_id, template_id);
             },
             py::arg("class_id"), py::arg("template_id"),
             "Templates of all pyramid levels; [0] is the full-resolution one used for drawing.")

        .def("num_templates",
             [](const PyDetector &d, const py::object &class_id) {
                 ReadLock lk(d.lock);
                 return class_id.is_none() ? d.numTemplates() : d.numTemplates(class_id.cast<std::string>());
             },
             py::arg("class_id") = py::none())
        .def("num_classes", [](const PyDetector &d) { ReadLock lk(d.lock); return d.numClasses(); })
        .def("class_ids", [](const PyDetector &d) { ReadLock lk(d.lock); return d.classIds(); })

        .def("write_classes",
             [](const PyDetector &d, const py::object &format) {
                 std::string f = to_path(format);
                 check_class_format(f);
                 ReadLock lk(d.lock);
                 d.writeClasses(f);
             },
             py::arg("format") = "templates_%s.yml.gz",
             "Write one file per class; '%s' in `format` is replaced by the class id.")
        .def("read_classes",
             [](PyDetector &d, const py::object &class_ids, const py::object &format) {
                 std::vector<std::string> ids = to_class_ids(class_ids);
                 std::string f = to_path(format);
                 check_class_format(f);
                 for (const std::string &id : ids)
                     require_readable(cv::format(f.c_str(), id.c_str()));
                 WriteLock lk(d.lock);
                 d.readClasses(ids, f);
             },
             py::arg("class_ids"), py::arg("format") = "templates_%s.yml.gz",
             "Load classes written by write_classes (or by the C++ test program). The detector must "
             "use the same number of pyramid levels as the files.")

        .def("write",
             [](const PyDetector &d, const py::object &path) {
                 std::string p = to_path(path);
                 cv::FileStorage fs(p, cv::FileStorage::WRITE);
                 if (!fs.isOpened())
                     throw py::value_error("cannot write " + p);
                 ReadLock lk(d.lock);
                 d.write(fs);
             },
             py::arg("path"), "Save the detector settings (T, thresholds, num_features), not the templates.")
        .def("read",
             [](PyDetector &d, const py::object &path) {
                 std::string p = to_path(path);
                 require_readable(p);
                 cv::FileStorage fs(p, cv::FileStorage::READ);
                 if (!fs.isOpened())
                     throw py::value_error("cannot read " + p);
                 WriteLock lk(d.lock);
                 d.read(fs.root());
             },
             py::arg("path"), "Load settings saved by write(). Removes all templates.")

        // In-memory (de)serialization: the text is what write_classes puts in a file,
        // so Python can do the file I/O (paths with non-ASCII characters work).
        .def("class_to_string",
             [](const PyDetector &d, const std::string &class_id) {
                 ReadLock lk(d.lock);
                 if (!d.hasClass(class_id))
                     throw py::key_error("no class '" + class_id + "'");
                 cv::FileStorage fs(".yaml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
                 d.writeClass(class_id, fs);
                 return fs.releaseAndGetString();
             },
             py::arg("class_id"), "The templates of one class as YAML text (same format as write_classes).")
        .def("read_class_string",
             [](PyDetector &d, const std::string &text, const std::string &class_id) {
                 cv::FileStorage fs(text, cv::FileStorage::READ | cv::FileStorage::MEMORY);
                 if (!fs.isOpened())
                     throw py::value_error("not a template YAML/XML text");
                 std::string id = class_id.empty() ? std::string(fs["class_id"]) : class_id;
                 WriteLock lk(d.lock);
                 if (d.hasClass(id))
                     throw py::value_error("class '" + id + "' is already loaded (remove_class first)");
                 return d.readClass(fs.root(), id);
             },
             py::arg("text"), py::arg("class_id") = "",
             "Load a class from class_to_string() text, optionally under another class id. Returns the id.")
        .def("remove_class",
             [](PyDetector &d, const std::string &class_id) {
                 WriteLock lk(d.lock);
                 return d.removeClass(class_id);
             },
             py::arg("class_id"), "Remove a class and its templates. Returns False if there was none.")
        .def("has_class",
             [](const PyDetector &d, const std::string &class_id) {
                 ReadLock lk(d.lock);
                 return d.hasClass(class_id);
             },
             py::arg("class_id"))

        .def("release_match_buffers", &PyDetector::releaseMatchBuffers,
             "Free the buffers match() keeps for reuse (about 20 bytes per image pixel).")

        .def("__repr__", [](const PyDetector &d) {
            ReadLock lk(d.lock);
            std::string T;
            for (int t : detector_T(d))
                T += (T.empty() ? "" : ", ") + std::to_string(t);
            return "Detector(num_features=" + std::to_string(d.getModalities()->num_features) + ", T=[" + T +
                   "], weak_threshold=" + float_str(d.getModalities()->weak_threshold) +
                   ", strong_threshold=" + float_str(d.getModalities()->strong_threshold) +
                   "; classes=" + std::to_string(d.numClasses()) +
                   ", templates=" + std::to_string(d.numTemplates()) + ")";
        });

    // --- shapeInfo_producer ----------------------------------------------------------
    py::class_<shapeInfo_producer::Info>(m, "Info")
        .def(py::init<float, float>(), py::arg("angle"), py::arg("scale"))
        .def_readwrite("angle", &shapeInfo_producer::Info::angle)
        .def_readwrite("scale", &shapeInfo_producer::Info::scale)
        .def("__repr__", [](const shapeInfo_producer::Info &i) {
            return "Info(angle=" + float_str(i.angle) + ", scale=" + float_str(i.scale) + ")";
        });

    py::class_<shapeInfo_producer>(m, "ShapeInfoProducer",
                                   "Generates rotated / scaled copies of a training image (as the C++ demo).")
        .def(py::init([](const py::object &src, const py::object &mask) {
                 MatView s = as_mat(src, "src", false, false);
                 MatView k = as_mat(mask, "mask", true, true);
                 check_mask(k, s);
                 // own the pixels: the producer outlives the numpy arrays
                 return new shapeInfo_producer(s.mat.clone(), k.mat.empty() ? cv::Mat() : k.mat.clone());
             }),
             py::arg("src"), py::arg("mask") = py::none())
        .def_readwrite("angle_range", &shapeInfo_producer::angle_range,
                       "[] (just 0), [angle] or [first, last] in degrees. Assign a new list to change it.")
        .def_readwrite("scale_range", &shapeInfo_producer::scale_range, "[] (just 1), [scale] or [first, last]")
        .def_readwrite("angle_step", &shapeInfo_producer::angle_step)
        .def_readwrite("scale_step", &shapeInfo_producer::scale_step)
        .def_readwrite("eps", &shapeInfo_producer::eps)
        .def_readwrite("infos", &shapeInfo_producer::infos, "filled by produce_infos()")
        .def("produce_infos", &shapeInfo_producer::produce_infos)
        .def_property_readonly("src", [](const shapeInfo_producer &p) { return to_array(p.src); })
        .def_property_readonly("mask", [](const shapeInfo_producer &p) { return to_array(p.mask); })
        .def("src_of", [](shapeInfo_producer &p, const shapeInfo_producer::Info &i) { return to_array(p.src_of(i)); },
             py::arg("info"))
        .def("mask_of", [](shapeInfo_producer &p, const shapeInfo_producer::Info &i) { return to_array(p.mask_of(i)); },
             py::arg("info"))
        .def_static("transform",
                    [](const py::object &src, float angle, float scale) {
                        MatView s = as_mat(src, "src", false, false);
                        return to_array(shapeInfo_producer::transform(s.mat, angle, scale));
                    },
                    py::arg("src"), py::arg("angle"), py::arg("scale"),
                    "Rotate (degrees, counter-clockwise) and scale around the image center, same size.")
        .def_static("save_infos",
                    [](std::vector<shapeInfo_producer::Info> infos, const py::object &path) {
                        shapeInfo_producer::save_infos(infos, to_path(path));
                    },
                    py::arg("infos"), py::arg("path"))
        .def_static("load_infos",
                    [](const py::object &path) {
                        std::string p = to_path(path);
                        require_readable(p);
                        if (!cv::FileStorage(p, cv::FileStorage::READ).isOpened())
                            throw py::value_error("cannot read " + p);
                        return shapeInfo_producer::load_infos(p);
                    },
                    py::arg("path"));
}
