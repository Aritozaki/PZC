// Command-line and parameter-file handling shared by the pzc programs.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core.hpp"

namespace zeta {
namespace cli {

inline std::string trim(const std::string& text) {
    const size_t a = text.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return text.substr(a, text.find_last_not_of(" \t\r\n") - a + 1);
}

inline double to_number(const std::string& key, const std::string& text) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (text.empty() || *end != '\0' || !std::isfinite(v)) {
        throw std::runtime_error("bad value for '" + key + "': " + text);
    }
    return v;
}

inline int to_count(const std::string& key, const std::string& text, int max) {
    const double v = to_number(key, text);
    if (v < 1 || v > max || v != std::floor(v)) {
        throw std::runtime_error("'" + key + "' must be an integer in [1, " + std::to_string(max) + "]");
    }
    return static_cast<int>(v);
}

inline bool is_bool_word(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), ::tolower);
    for (const char* word : {"true", "false", "yes", "no", "on", "off", "1", "0"}) {
        if (text == word) return true;
    }
    return false;
}

inline bool to_bool(const std::string& key, std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), ::tolower);
    if (text == "true" || text == "yes" || text == "1" || text == "on") return true;
    if (text == "false" || text == "no" || text == "0" || text == "off") return false;
    throw std::runtime_error("'" + key + "' must be true or false, got: " + text);
}

// key = value lines; '#' or ';' starts a comment; keys are case-insensitive. Calls
// set(key, value) for every line; errors are reported as file:line.
template <class Setter>
void read_ini(const std::string& path, Setter&& set) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::string> seen;
    std::string line;
    for (int number = 1; std::getline(in, line); ++number) {
        const std::string where = path + ":" + std::to_string(number) + ": ";
        for (size_t c = 0; c < line.size(); ++c) {
            if ((line[c] == '#' || line[c] == ';') && (c == 0 || line[c - 1] == ' ' || line[c - 1] == '\t')) {
                line.erase(c);
                break;
            }
        }
        line = trim(line);
        if (line.empty()) continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) throw std::runtime_error(where + "expected 'name = value'");
        std::string key = trim(line.substr(0, eq));
        std::transform(key.begin(), key.end(), key.begin(), ::tolower);
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) {
            throw std::runtime_error(where + "'" + key + "' is set twice");
        }
        seen.push_back(key);
        try {
            set(key, trim(line.substr(eq + 1)));
        } catch (const std::exception& e) {
            throw std::runtime_error(where + e.what());
        }
    }
}

// pzc [parameter.ini] [--name value ...]. The file is read first, then the flags, so that a
// flag overrides the file. A name listed in `switches` may be given bare ("--isosceles") or
// with a true/false value.
template <class Setter>
void parse_arguments(int argc, char** argv, const char* usage,
                     std::initializer_list<const char*> switches, Setter&& set) {
    std::string ini;
    std::vector<std::pair<std::string, std::string>> flags;
    for (int a = 1; a < argc; ++a) {
        const std::string f = argv[a];
        if (f == "--help" || f == "-h") {
            std::fputs(usage, stdout);
            std::exit(0);
        }
        if (f.compare(0, 2, "--") != 0) {
            if (!ini.empty()) throw std::runtime_error("more than one parameter file given");
            ini = f;
            continue;
        }
        const std::string name = f.substr(2);
        bool is_switch = false;
        for (const char* s : switches) is_switch = is_switch || name == s;
        if (is_switch) {
            std::string value = "true";
            if (a + 1 < argc && is_bool_word(argv[a + 1])) value = argv[++a];
            flags.emplace_back(name, value);
        } else {
            if (a + 1 >= argc) throw std::runtime_error("missing value for " + f);
            flags.emplace_back(name, argv[++a]);
        }
    }
    if (!ini.empty()) read_ini(ini, set);
    for (const auto& kv : flags) set(kv.first, kv.second);
}

// Text catalogue: one point per line, x y z first; commas allowed, '#' lines skipped.
inline std::vector<Vec3> read_catalogue(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Vec3> points;
    std::string line;
    for (size_t number = 1; std::getline(in, line); ++number) {
        std::replace(line.begin(), line.end(), ',', ' ');
        const size_t start = line.find_first_not_of(" \t\r");
        if (start == std::string::npos || line[start] == '#') continue;
        std::istringstream row(line);
        Vec3 p;
        if (!(row >> p.x >> p.y >> p.z) || !std::isfinite(p.x + p.y + p.z)) {
            throw std::runtime_error(path + ": bad line " + std::to_string(number));
        }
        points.push_back(p);
    }
    return points;
}

// The exact RR (and RRR, DRR) of a periodic box assumes the points fill the whole box. A
// catalogue that spans much less than `box` along an axis almost always means a wrong `box`.
inline void warn_if_not_filling_box(const char* name, const std::vector<Vec3>& points, double box) {
    if (points.empty()) return;
    double lo[3] = {points[0].x, points[0].y, points[0].z}, hi[3] = {lo[0], lo[1], lo[2]};
    for (const Vec3& p : points) {
        const double c[3] = {p.x, p.y, p.z};
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], c[a]);
            hi[a] = std::max(hi[a], c[a]);
        }
    }
    const double span[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    if (*std::min_element(span, span + 3) < 0.8 * box) {
        std::fprintf(stderr,
                     "warning: the %s catalogue spans only %.6g x %.6g x %.6g, much less than box = %.6g.\n"
                     "         Is 'box' the side of the periodic box the points fill? The exact (analytic) pair,\n"
                     "         triplet counts assume they fill it.\n",
                     name, span[0], span[1], span[2], box);
    }
}

}  // namespace cli
}  // namespace zeta
