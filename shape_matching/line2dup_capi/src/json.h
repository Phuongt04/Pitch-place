// Minimal JSON reader / number formatting, enough for model.json.
#pragma once

#include <charconv>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace l2d
{

struct JsonError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

struct Json
{
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> items;                           // Array
    std::vector<std::pair<std::string, Json>> fields;  // Object, in file order

    const Json *find(const std::string &key) const
    {
        for (const auto &f : fields)
            if (f.first == key)
                return &f.second;
        return nullptr;
    }
    const Json &at(const std::string &key) const
    {
        const Json *j = find(key);
        if (!j)
            throw JsonError("missing \"" + key + "\"");
        return *j;
    }
    double num() const
    {
        if (type != Number)
            throw JsonError("a number was expected");
        return number;
    }
    int integer() const
    {
        double v = num();
        if (v != std::floor(v) || std::fabs(v) > 2e9)
            throw JsonError("an integer was expected");
        return int(v);
    }
    bool flag() const
    {
        if (type != Bool)
            throw JsonError("true/false was expected");
        return boolean;
    }
    const std::string &text() const
    {
        if (type != String)
            throw JsonError("a string was expected");
        return str;
    }
    const std::vector<Json> &array(size_t n = size_t(-1)) const
    {
        if (type != Array)
            throw JsonError("an array was expected");
        if (n != size_t(-1) && items.size() != n)
            throw JsonError("an array of " + std::to_string(n) + " values was expected");
        return items;
    }
};

class JsonParser
{
public:
    static Json parse(const std::string &text)
    {
        JsonParser p(text);
        if (p.s_.size() >= 3 && (unsigned char)p.s_[0] == 0xEF && (unsigned char)p.s_[1] == 0xBB &&
            (unsigned char)p.s_[2] == 0xBF)
            p.i_ = 3;  // UTF-8 BOM
        Json j = p.value(0);
        p.ws();
        if (p.i_ != p.s_.size())
            p.fail("unexpected text after the end");
        return j;
    }

private:
    explicit JsonParser(const std::string &s) : s_(s) {}
    const std::string &s_;
    size_t i_ = 0;

    [[noreturn]] void fail(const std::string &what) const
    {
        throw JsonError("JSON error at byte " + std::to_string(i_) + ": " + what);
    }
    void ws()
    {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r'))
            ++i_;
    }
    bool literal(const char *word)
    {
        size_t n = std::char_traits<char>::length(word);
        if (s_.compare(i_, n, word) != 0)
            return false;
        i_ += n;
        return true;
    }
    Json value(int depth)
    {
        if (depth > 64)
            fail("nested too deeply");
        ws();
        if (i_ >= s_.size())
            fail("unexpected end");
        Json j;
        char c = s_[i_];
        if (c == '{')
        {
            j.type = Json::Object;
            ++i_;
            ws();
            if (i_ < s_.size() && s_[i_] == '}')
                return ++i_, j;
            for (;;)
            {
                ws();
                if (i_ >= s_.size() || s_[i_] != '"')
                    fail("a key was expected");
                std::string key = string();
                ws();
                if (i_ >= s_.size() || s_[i_] != ':')
                    fail("':' was expected");
                ++i_;
                j.fields.emplace_back(std::move(key), value(depth + 1));
                ws();
                if (i_ < s_.size() && s_[i_] == ',')
                {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == '}')
                    return ++i_, j;
                fail("',' or '}' was expected");
            }
        }
        if (c == '[')
        {
            j.type = Json::Array;
            ++i_;
            ws();
            if (i_ < s_.size() && s_[i_] == ']')
                return ++i_, j;
            for (;;)
            {
                j.items.push_back(value(depth + 1));
                ws();
                if (i_ < s_.size() && s_[i_] == ',')
                {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == ']')
                    return ++i_, j;
                fail("',' or ']' was expected");
            }
        }
        if (c == '"')
        {
            j.type = Json::String;
            j.str = string();
            return j;
        }
        if (literal("true"))
            return j.type = Json::Bool, j.boolean = true, j;
        if (literal("false"))
            return j.type = Json::Bool, j.boolean = false, j;
        if (literal("null"))
            return j;
        if (c == '-' || (c >= '0' && c <= '9'))
        {
            j.type = Json::Number;
            const char *b = s_.data() + i_, *e = s_.data() + s_.size();
            auto r = std::from_chars(b, e, j.number);  // locale independent
            if (r.ec != std::errc())
                fail("bad number");
            i_ += size_t(r.ptr - b);
            return j;
        }
        fail("unexpected character");
    }
    unsigned hex4()
    {
        if (i_ + 4 > s_.size())
            fail("bad \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k)
        {
            char h = s_[i_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= unsigned(h - '0');
            else if (h >= 'a' && h <= 'f') v |= unsigned(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= unsigned(h - 'A' + 10);
            else fail("bad \\u escape");
        }
        return v;
    }
    static void utf8(std::string &out, unsigned cp)
    {
        if (cp < 0x80)
            out += char(cp);
        else if (cp < 0x800)
            out += char(0xC0 | (cp >> 6)), out += char(0x80 | (cp & 0x3F));
        else if (cp < 0x10000)
            out += char(0xE0 | (cp >> 12)), out += char(0x80 | ((cp >> 6) & 0x3F)), out += char(0x80 | (cp & 0x3F));
        else
            out += char(0xF0 | (cp >> 18)), out += char(0x80 | ((cp >> 12) & 0x3F)),
                out += char(0x80 | ((cp >> 6) & 0x3F)), out += char(0x80 | (cp & 0x3F));
    }
    std::string string()
    {
        ++i_;  // opening quote
        std::string out;
        for (;;)
        {
            if (i_ >= s_.size())
                fail("unterminated string");
            char c = s_[i_++];
            if (c == '"')
                return out;
            if ((unsigned char)c < 0x20)
                fail("control character in a string");
            if (c != '\\')
            {
                out += c;
                continue;
            }
            if (i_ >= s_.size())
                fail("unterminated string");
            char e = s_[i_++];
            switch (e)
            {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u':
            {
                unsigned cp = hex4();
                if (cp >= 0xD800 && cp < 0xDC00 && i_ + 1 < s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u')
                {
                    i_ += 2;
                    unsigned lo = hex4();
                    if (lo < 0xDC00 || lo > 0xDFFF)
                        fail("bad surrogate pair");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                utf8(out, cp);
                break;
            }
            default:
                fail("bad escape");
            }
        }
    }
};

/// Shortest text that reads back as the same double, Python style ("30.0", "0.85").
inline std::string json_number(double v)
{
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof(buf), v);
    std::string s(buf, r.ptr);
    if (s.find_first_of(".eEni") == std::string::npos)
        s += ".0";
    return s;
}

/// JSON string literal; non-ASCII UTF-8 is kept as is (like json.dumps(ensure_ascii=False)).
inline std::string json_string(const std::string &s)
{
    std::string out = "\"";
    for (unsigned char c : s)
    {
        switch (c)
        {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (c < 0x20)
            {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            }
            else
                out += char(c);
        }
    }
    return out + "\"";
}

}  // namespace l2d
