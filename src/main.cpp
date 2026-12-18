// Connected 3PCF zeta(r1, r2, phi) in a periodic cubic box.
// DDD and DDR are counted by brute force; DRR and RRR are analytic.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "count.hpp"

namespace {

const double kPi = std::acos(-1.0);

struct Options {
    std::string data, randoms, output = "zeta.txt";
    double box = 0, rmin = 0, rmax = 0;
    int nr = 0, nphi = 0;
    bool isosceles = false;
    zeta::Precision precision = zeta::Precision::Double;
    uint64_t batch = uint64_t(1) << 30;
};

const char* kUsage =
    "usage: pzc parameter.ini\n"
    "       pzc parameter.ini --rmax 120      (command-line options override the file)\n"
    "\n"
    "Parameters (the same names are accepted in the file and as --name VALUE):\n"
    "  data        catalogue of data points: text, one point per line, x y z first\n"
    "  randoms     catalogue of random points, same format\n"
    "  output      output file (default zeta.txt)\n"
    "  box         side length of the periodic box\n"
    "  rmin, rmax  range of the two legs r1 and r2; rmax <= box/2\n"
    "  nr          number of linear radial bins\n"
    "  nphi        number of linear bins in the angle phi, 0 to 180 degrees\n"
    "  isosceles   true: only r1 bin = r2 bin (default false)\n"
    "  precision   double (default, exact) or single (faster on most GPUs; angle test only)\n"
    "  batch       approximate operations per kernel launch (default 2^30)\n"
    "See parameter.ini in the repository for a commented example.\n";

std::string trim(const std::string& text) {
    const size_t a = text.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return text.substr(a, text.find_last_not_of(" \t\r\n") - a + 1);
}

double to_number(const std::string& key, const std::string& text) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (text.empty() || *end != '\0' || !std::isfinite(v)) {
        throw std::runtime_error("bad value for '" + key + "': " + text);
    }
    return v;
}

int to_count(const std::string& key, const std::string& text, int max) {
    const double v = to_number(key, text);
    if (v < 1 || v > max || v != std::floor(v)) {
        throw std::runtime_error("'" + key + "' must be an integer in [1, " + std::to_string(max) + "]");
    }
    return static_cast<int>(v);
}

bool to_bool(const std::string& key, std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), ::tolower);
    if (text == "true" || text == "yes" || text == "1" || text == "on") return true;
    if (text == "false" || text == "no" || text == "0" || text == "off") return false;
    throw std::runtime_error("'" + key + "' must be true or false, got: " + text);
}

zeta::Precision to_precision(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), ::tolower);
    if (text == "double") return zeta::Precision::Double;
    if (text == "single") return zeta::Precision::Single;
    throw std::runtime_error("'precision' must be double or single, got: " + text);
}

const char* precision_name(zeta::Precision p) {
    return p == zeta::Precision::Single ? "single" : "double";
}

void set_option(Options& o, const std::string& key, const std::string& value) {
    if (key == "data") o.data = value;
    else if (key == "randoms") o.randoms = value;
    else if (key == "output" || key == "out") o.output = value;
    else if (key == "box") o.box = to_number(key, value);
    else if (key == "rmin") o.rmin = to_number(key, value);
    else if (key == "rmax") o.rmax = to_number(key, value);
    else if (key == "nr") o.nr = to_count(key, value, 1000);
    else if (key == "nphi") o.nphi = to_count(key, value, zeta::kMaxPhiBins);
    else if (key == "isosceles") o.isosceles = to_bool(key, value);
    else if (key == "precision") o.precision = to_precision(value);
    else if (key == "batch") {
        const double v = to_number(key, value);
        if (v < 1 || v > 1e15) throw std::runtime_error("'batch' out of range");
        o.batch = static_cast<uint64_t>(v);
    } else {
        throw std::runtime_error("unknown parameter '" + key + "'");
    }
}

// key = value lines; '#' or ';' starts a comment; keys are case-insensitive.
void read_ini(Options& o, const std::string& path) {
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
            set_option(o, key, trim(line.substr(eq + 1)));
        } catch (const std::exception& e) {
            throw std::runtime_error(where + e.what());
        }
    }
}

Options parse(int argc, char** argv) {
    Options o;
    std::string ini;
    std::vector<std::pair<std::string, std::string>> flags;
    for (int a = 1; a < argc; ++a) {
        const std::string f = argv[a];
        if (f == "--help" || f == "-h") { std::fputs(kUsage, stdout); std::exit(0); }
        if (f.compare(0, 2, "--") != 0) {
            if (!ini.empty()) throw std::runtime_error("more than one parameter file given");
            ini = f;
        } else if (f == "--isosceles") {
            // Either a bare switch or followed by a value such as "false".
            std::string value = "true";
            if (a + 1 < argc) {
                std::string next = argv[a + 1];
                std::transform(next.begin(), next.end(), next.begin(), ::tolower);
                for (const char* word : {"true", "false", "yes", "no", "on", "off", "1", "0"}) {
                    if (next == word) { value = argv[++a]; break; }
                }
            }
            flags.emplace_back("isosceles", value);
        } else {
            if (a + 1 >= argc) throw std::runtime_error("missing value for " + f);
            flags.emplace_back(f.substr(2), argv[++a]);
        }
    }
    if (!ini.empty()) read_ini(o, ini);
    for (const auto& kv : flags) set_option(o, kv.first, kv.second);

    if (o.data.empty() || o.randoms.empty()) throw std::runtime_error("'data' and 'randoms' are required");
    if (!(o.box > 0)) throw std::runtime_error("'box' must be positive");
    if (!(o.rmin >= 0 && o.rmax > o.rmin)) throw std::runtime_error("need 0 <= rmin < rmax");
    // Beyond L/2 the periodic images overlap and the analytic volumes are wrong.
    if (o.rmax > o.box / 2) throw std::runtime_error("rmax must not exceed box/2");
    if (o.nr < 1) throw std::runtime_error("'nr' is required");
    if (o.nphi < 1) throw std::runtime_error("'nphi' is required");
    return o;
}

std::vector<zeta::Vec3> read_catalogue(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<zeta::Vec3> points;
    std::string line;
    for (size_t number = 1; std::getline(in, line); ++number) {
        std::replace(line.begin(), line.end(), ',', ' ');
        const size_t start = line.find_first_not_of(" \t\r");
        if (start == std::string::npos || line[start] == '#') continue;
        std::istringstream row(line);
        zeta::Vec3 p;
        if (!(row >> p.x >> p.y >> p.z) || !std::isfinite(p.x + p.y + p.z)) {
            throw std::runtime_error(path + ": bad line " + std::to_string(number));
        }
        points.push_back(p);
    }
    return points;
}

zeta::Binning make_binning(const Options& o) {
    zeta::Binning b{};
    b.box = o.box;
    b.rmin = o.rmin;
    b.rmax = o.rmax;
    b.nr = o.nr;
    b.nphi = o.nphi;
    b.inv_dr = o.nr / (o.rmax - o.rmin);
    b.isosceles = o.isosceles;
    for (int p = 0; p <= o.nphi; ++p) b.cos_edge[p] = std::cos(kPi * p / o.nphi);
    b.cos_edge[0] = 1.0;
    b.cos_edge[o.nphi] = -1.0;
    return b;
}

// Probability that one (vertex, unordered leg pair) of uniform random points
// lands in bin (b1, b2, p):
//   V1 V2 (cos phi_lo - cos phi_hi) / (2 V^2),  halved if b1 == b2
// because the two legs are then interchangeable.
double uniform_fraction(const zeta::Binning& b, int b1, int b2, int p) {
    const double dr = (b.rmax - b.rmin) / b.nr;
    auto shell = [&](int i) {
        const double lo = b.rmin + i * dr, hi = b.rmin + (i + 1) * dr;
        return 4.0 * kPi / 3.0 * (hi - lo) * (hi * hi + hi * lo + lo * lo);
    };
    const double volume = b.box * b.box * b.box;
    const double f = (shell(b1) / volume) * (shell(b2) / volume) *
                     (b.cos_edge[p] - b.cos_edge[p + 1]) / 2.0;
    return b1 == b2 ? f / 2.0 : f;
}

void write_results(const Options& o, const zeta::Binning& b, size_t nd, size_t nr,
                   const std::vector<uint64_t>& ddd, const std::vector<uint64_t>& ddr) {
    FILE* out = std::fopen(o.output.c_str(), "w");
    if (!out) throw std::runtime_error("cannot write " + o.output);

    const double D = static_cast<double>(nd), R = static_cast<double>(nr);
    const double norm_ddd = D * (D - 1) * (D - 2);
    const double norm_ddr = 3.0 * D * (D - 1) * R;
    const double norm_drr = 3.0 * D * R * (R - 1);
    const double norm_rrr = R * (R - 1) * (R - 2);
    const double dr = (b.rmax - b.rmin) / b.nr;

    // Fixed-width columns, right-aligned, two spaces apart. Data lines start with
    // two spaces so that they line up with the header's "# ".
    std::fprintf(out, "# N_data=%zu N_random=%zu box=%.10g isosceles=%s precision=%s\n", nd, nr, o.box,
                 o.isosceles ? "yes" : "no", precision_name(o.precision));
    std::fprintf(out, "# DDD and DDR are counted; DRR and RRR are analytic.\n");
    std::fprintf(out, "# DDR and DRR are summed over the three vertex types. r in the units of the box, phi in degrees.\n");
    std::fprintf(out, "# %10s  %10s  %10s  %10s  %8s  %8s  %14s  %14s  %20s  %20s  %16s\n",
                 "r1_lo", "r1_hi", "r2_lo", "r2_hi", "phi_lo", "phi_hi", "DDD", "DDR", "DRR", "RRR", "zeta");

    for (int b1 = 0; b1 < b.nr; ++b1) {
        const int last = b.isosceles ? b1 : b.nr - 1;
        for (int b2 = b1; b2 <= last; ++b2) {
            for (int p = 0; p < b.nphi; ++p) {
                const size_t n = static_cast<size_t>(b.shape_index(b1, b2)) * b.nphi + p;
                const double f = uniform_fraction(b, b1, b2, p);
                const double ddd_hat = ddd[n] / norm_ddd;
                const double ddr_hat = ddr[n] / norm_ddr;
                const double drr_hat = f, rrr_hat = f;  // exact in a periodic box
                const double z = (ddd_hat - 3 * ddr_hat + 3 * drr_hat - rrr_hat) / rrr_hat;
                std::fprintf(out, "  %10.4f  %10.4f  %10.4f  %10.4f  %8.3f  %8.3f  %14llu  %14llu  %20.12e  %20.12e  %16.12f\n",
                             b.rmin + b1 * dr, b.rmin + (b1 + 1) * dr,
                             b.rmin + b2 * dr, b.rmin + (b2 + 1) * dr,
                             180.0 * p / b.nphi, 180.0 * (p + 1) / b.nphi,
                             static_cast<unsigned long long>(ddd[n]),
                             static_cast<unsigned long long>(ddr[n]),
                             f * norm_drr, f * norm_rrr, z);
            }
        }
    }
    if (std::fclose(out) != 0) throw std::runtime_error("error writing " + o.output);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        const zeta::Binning binning = make_binning(o);
        const std::vector<zeta::Vec3> data = read_catalogue(o.data);
        const std::vector<zeta::Vec3> randoms = read_catalogue(o.randoms);
        if (data.size() < 3) throw std::runtime_error("need at least 3 data points");
        if (randoms.size() < 3) throw std::runtime_error("need at least 3 random points");
        std::fprintf(stderr, "data: %zu   randoms: %zu   bins: %d   precision: %s\n",
                     data.size(), randoms.size(), binning.nbins(), precision_name(o.precision));

        const zeta::Counts counts =
            zeta::count_triplets(binning, data, randoms, o.batch, o.precision);
        write_results(o, binning, data.size(), randoms.size(), counts.ddd, counts.ddr);
        std::fprintf(stderr, "wrote %s\n", o.output.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n(pzc --help lists the parameters)\n", e.what());
        return 1;
    }
}
