// Ported from OrcaFS-NeotkoCM @ v1.9 (Neotko / ratdoux FullSpectrum / Snapmaker). See docs/superpowers/exploration/2026-06-11-colormix-port-recon.md
// NEOTKO_COLORMIX_TAG_START
// Neotko Surface ColorMix + MultiPass Blend — Implementation
// Multi-tool distribution for top/penultimate surface layers
// Author: Neotko
// NEOTKO_COLORMIX_TAG_END

#include "SurfaceColorMix.hpp"
#include "ExtrusionEntity.hpp"
#include "ExtrusionEntityCollection.hpp"
#include "PrintConfig.hpp"
#include "Print.hpp"                  // NEOTKO_PROFILE_TAG — PrintObject access
#include "Model.hpp"                  // NEOTKO_PROFILE_TAG — ModelObject/Volume access
#include "ClipperUtils.hpp"           // NEOTKO_PROFILE_TAG — Fase 6c: union_ex for footprint mask
#include "SurfaceEffectProfile.hpp"   // NEOTKO_PROFILE_TAG — painted-profile lookup
#include "GCodeWriter.hpp"  // NEOTKO_NEOWEAVING_TAG — must be outside namespace Slic3r
#include <cstdlib>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <limits>
#include <set>      // NEOTKO_COLORMIX: unique-tool check in build_tool_list_from_pattern
#include <mutex>    // NEOTKO_DEBUG: NeoDebug::write thread safety
#include <atomic>   // NEOTKO_DEBUG s79h: session-banner monotonic counter
#include <ctime>    // NEOTKO_DEBUG s79h: localtime + strftime for banner timestamp
#include <sstream>  // NEOTKO_DEBUG s79h: banner formatting
#include <numeric>  // NEOTKO_COLORMIX s58: std::iota for lane_mode sort indices
#include <nlohmann/json.hpp> // NEOTKO_PATHBLEND_TAG s69: miniblob JSON round-trip

namespace Slic3r {

// NEOTKO_DEBUG_TAG_START
// NeoDebug — centralised debug channel implementation.
// One log file per channel, guarded by its env var or ORCA_DEBUG_ALL.
// Thread-safe writes via a single global mutex (debug only, no perf concern).
namespace NeoDebug {
    struct ChanInfo { const char* env_var; const char* log_path; };
    static constexpr ChanInfo k_chans[CH_COUNT] = {
        { "ORCA_DEBUG_COLORMIX",    "/tmp/neotko_colormix.log"    },
        { "ORCA_DEBUG_MULTIPASS",   "/tmp/neotko_multipass.log"   },
        { "ORCA_DEBUG_PENULTIMATE", "/tmp/neotko_penultimate.log" },
        { "ORCA_DEBUG_TOOLORDER",   "/tmp/neotko_toolorder.log"   },
        { "ORCA_DEBUG_ZBLEND",      "/tmp/neotko_zblend.log"      },
        { "ORCA_DEBUG_WIPETOWER",   "/tmp/neotko_wipetower.log"   },
        { "ORCA_DEBUG_PROFILE",     "/tmp/neotko_profile.log"     }, // NEOTKO_PROFILE_TAG
        { "ORCA_DEBUG_DISPATCH",    "/tmp/neotko_dispatch.log"    }, // NEOTKO_NEOARACHNE_TAG s95
    };

    bool enabled(Channel c)
    {
        // Static arrays — safe: worst case is benign double-init from two threads.
        static bool s_checked[CH_COUNT] = {};
        static bool s_active [CH_COUNT] = {};
        const int idx = static_cast<int>(c);
        if (!s_checked[idx]) {
            s_active [idx] = (std::getenv(k_chans[idx].env_var) != nullptr)
                           || (std::getenv("ORCA_DEBUG_ALL")    != nullptr);
            s_checked[idx] = true;
        }
        return s_active[idx];
    }

    void write(Channel c, const std::string& msg)
    {
        static std::mutex s_mtx;
        std::lock_guard<std::mutex> lk(s_mtx);
        std::ofstream f(k_chans[static_cast<int>(c)].log_path, std::ios::app);
        if (f.is_open()) f << msg << "\n";
    }

    // NEOTKO_DEBUG_TAG s79h — session banner. Writes the same separator line to
    // every channel that is currently active. Process-wide monotonic counter +
    // wall-clock HH:MM:SS so the user can correlate a specific slice across all
    // /tmp/neotko_*.log files. Cheap; only fires once per call.
    void write_session_banner(const std::string& tag)
    {
        static std::atomic<int> s_slice_n{0};
        const int n = ++s_slice_n;

        // Format HH:MM:SS in local time.
        const std::time_t now = std::time(nullptr);
        std::tm tm_local{};
#ifdef _WIN32
        localtime_s(&tm_local, &now);
#else
        localtime_r(&now, &tm_local);
#endif
        char ts[16] = "??:??:??";
        std::strftime(ts, sizeof(ts), "%H:%M:%S", &tm_local);

        std::ostringstream oss;
        oss << "\n============= [" << ts << "] SLICE #" << n
            << "  " << tag << "  =============";
        const std::string banner = oss.str();

        // Write to every channel that is enabled. We bypass enabled() here only
        // to ensure the banner appears even if the channel cache hasn't been
        // queried yet — but still honour env-gating to avoid creating spurious
        // logs for channels the user didn't enable.
        for (int i = 0; i < CH_COUNT; ++i)
            if (enabled(static_cast<Channel>(i)))
                write(static_cast<Channel>(i), banner);
    }
} // namespace NeoDebug
// NEOTKO_DEBUG_TAG_END

// NEOTKO_COLORMIX_TAG_START

// ---------------------------------------------------------------------------
// optimize_tool_block_travel
// Nearest-neighbor sort within a single tool's path block.
// Considers both endpoints of each path so the polyline can be flipped to
// reduce travel. O(n²) — acceptable for typical surface line counts (~5-200).
// ---------------------------------------------------------------------------
static void optimize_tool_block_travel(std::vector<ExtrusionPath*>& paths)
{
    const size_t n = paths.size();
    if (n <= 1) return;

    std::vector<bool> used(n, false);
    std::vector<ExtrusionPath*> sorted;
    sorted.reserve(n);

    // Anchor to the first path in generation order (no prior knowledge of head pos).
    sorted.push_back(paths[0]);
    used[0] = true;
    Point cur = paths[0]->polyline.last_point();

    while (sorted.size() < n) {
        int    best_i    = -1;
        bool   best_flip = false;
        double best_d2   = std::numeric_limits<double>::max();

        for (size_t i = 0; i < n; ++i) {
            if (used[i]) continue;
            auto& pl = paths[i]->polyline;
            {
                double dx = (double)cur.x() - (double)pl.first_point().x();
                double dy = (double)cur.y() - (double)pl.first_point().y();
                double d2 = dx*dx + dy*dy;
                if (d2 < best_d2) { best_d2 = d2; best_i = (int)i; best_flip = false; }
            }
            {
                double dx = (double)cur.x() - (double)pl.last_point().x();
                double dy = (double)cur.y() - (double)pl.last_point().y();
                double d2 = dx*dx + dy*dy;
                if (d2 < best_d2) { best_d2 = d2; best_i = (int)i; best_flip = true; }
            }
        }
        if (best_i < 0) break;

        used[best_i] = true;
        if (best_flip)
            paths[best_i]->polyline.reverse();
        cur = paths[best_i]->polyline.last_point();
        sorted.push_back(paths[best_i]);
    }

    paths = std::move(sorted);
}

// ---------------------------------------------------------------------------
// split_path_into_lines
// Splits a flat zig-zag ExtrusionPath into individual lines by detecting
// direction changes (dot product < 0.94 ≈ 20° threshold).
// ---------------------------------------------------------------------------
static std::vector<Polyline> split_path_into_lines(const ExtrusionPath& path)
{
    const Points& pts = path.polyline.points;
    std::vector<Polyline> lines;
    if (pts.size() < 2) return lines;

    Polyline current;
    current.points.push_back(pts[0]);
    double prev_dx = 0, prev_dy = 0;
    bool has_prev = false;

    for (size_t i = 1; i < pts.size(); ++i) {
        double dx = static_cast<double>(pts[i].x() - pts[i-1].x());
        double dy = static_cast<double>(pts[i].y() - pts[i-1].y());
        double len = std::sqrt(dx*dx + dy*dy);
        if (len < 1.0) { current.points.push_back(pts[i]); continue; }
        double nx = dx/len, ny = dy/len;

        if (has_prev && (prev_dx*nx + prev_dy*ny) < 0.94) {
            current.points.push_back(pts[i]);
            if (current.points.size() >= 2) lines.push_back(std::move(current));
            current = Polyline();
            current.points.push_back(pts[i]);
            has_prev = false;
            continue;
        }
        current.points.push_back(pts[i]);
        prev_dx = nx; prev_dy = ny;
        has_prev = true;
    }
    if (current.points.size() >= 2) lines.push_back(std::move(current));
    return lines;
}

// ---------------------------------------------------------------------------
// Build active tool list from the 4 explicit slots (A, B, C, D).
// C and D are optional: -1 means disabled.
// ---------------------------------------------------------------------------
static std::vector<int> build_tool_list(const PrintRegionConfig& config)
{
    std::vector<int> tools;
    tools.push_back(config.interlayer_colormix_tool_a.value);
    tools.push_back(config.interlayer_colormix_tool_b.value);
    if (config.interlayer_colormix_tool_c.value >= 0)
        tools.push_back(config.interlayer_colormix_tool_c.value);
    if (config.interlayer_colormix_tool_d.value >= 0)
        tools.push_back(config.interlayer_colormix_tool_d.value);
    return tools;
}

// ---------------------------------------------------------------------------
// GCD helper for building minimum-length weighted sequences.
static int recipe_gcd(int a, int b) { return b == 0 ? a : recipe_gcd(b, a % b); }

// ---------------------------------------------------------------------------
// Bresenham-style dithering: distributes tool indices as uniformly as possible
// across a sequence of 'n' slots given integer weights for each tool.
//
// Each step: accumulate all weights into per-tool error counters, pick the tool
// with the highest counter, emit it, subtract total from that counter.
// This is identical to the greedy dithering algorithm in MixedFilamentManager
// for building gradient layer sequences — we apply it within a surface layer.
//
// Example: tool_weights = [(T0,37),(T3,11)], n=16
//   → T0,T0,T0,T0,T3,T0,T0,T0,T3,T0,T0,T0,T0,T3,T0,T0
//   Instead of the naive [T0×12,T3×4] which creates visible bands.
// ---------------------------------------------------------------------------
static std::vector<int> dither_sequence(
    const std::vector<std::pair<int,int>>& tool_weights, // (0-based idx, weight)
    int n)
{
    std::vector<int> seq;
    if (tool_weights.empty() || n <= 0) return seq;
    int total = 0;
    for (auto& tw : tool_weights) total += std::max(0, tw.second);
    if (total <= 0) return seq;
    seq.reserve(n);
    std::vector<int> err(tool_weights.size(), 0);
    for (int step = 0; step < n; ++step) {
        for (size_t i = 0; i < tool_weights.size(); ++i)
            err[i] += tool_weights[i].second;
        size_t best = 0;
        for (size_t i = 1; i < tool_weights.size(); ++i)
            if (err[i] > err[best]) best = i;
        seq.push_back(tool_weights[best].first);
        err[best] -= total;
    }
    return seq;
}

// ---------------------------------------------------------------------------
// Extract the FULL ordered physical tool sequence from a MixedFilament recipe.
// Returns 0-based tool indices with repetitions/distribution preserved so that
// ColorMix cycles through this list to reproduce the correct blend ratio.
//
// Priority order (mirrors MixedFilamentManager::resolve priority):
//   1. manual_pattern  — token sequence decoded verbatim; repetitions preserved.
//                        '1'→component_a, '2'→component_b, '3'-'9'→direct 1-based ID.
//                        User controls the exact interleave — no dithering applied.
//   2. gradient_component_ids + gradient_component_weights — Bresenham-dithered
//      sequence; "50/25/25" reduced by GCD ([2,1,1]) then dithered to length ≤ cap.
//   3. Ratio fallback  — component_a/component_b Bresenham-dithered with
//      ratio_a/ratio_b as weights, GCD-reduced.
//
// Cases 2 and 3 use dithering instead of naive concatenation so that tools are
// uniformly spread across the surface (avoids T0-band then T3-band visual artifacts).
// Max sequence length capped at 48.
// ---------------------------------------------------------------------------
static std::vector<int> extract_recipe_tools(const MixedFilament& mf, size_t num_physical)
{
    static constexpr int kMaxSeqLen = 48;

    // Helper: validate and convert 1-based physical ID to 0-based, or -1 if invalid.
    auto to_idx = [&](unsigned int phys_1based) -> int {
        return (phys_1based >= 1 && phys_1based <= (unsigned)num_physical)
            ? static_cast<int>(phys_1based) - 1 : -1;
    };

    if (!mf.manual_pattern.empty()) {
        // Manual pattern — decode tokens verbatim (explicit interleave, no dithering).
        std::vector<int> seq;
        for (char c : mf.manual_pattern) {
            if (c == ',') continue;
            int idx = -1;
            if      (c == '1') idx = to_idx(mf.component_a);
            else if (c == '2') idx = to_idx(mf.component_b);
            else if (c >= '3' && c <= '9') idx = to_idx(static_cast<unsigned int>(c - '0'));
            if (idx >= 0 && (int)seq.size() < kMaxSeqLen)
                seq.push_back(idx);
        }
        return seq;
    }

    if (!mf.gradient_component_ids.empty()) {
        // Gradient — parse IDs and weights, reduce by GCD, then Bresenham-dither.
        std::vector<unsigned int> ids;
        for (char c : mf.gradient_component_ids)
            if (c >= '1' && c <= '9') ids.push_back(static_cast<unsigned int>(c - '0'));

        std::vector<int> wts;
        if (!mf.gradient_component_weights.empty()) {
            std::istringstream ss(mf.gradient_component_weights);
            std::string tok;
            while (std::getline(ss, tok, '/'))
                try { wts.push_back(std::stoi(tok)); } catch (...) {}
        }
        while ((int)wts.size() < (int)ids.size())
            wts.push_back(ids.empty() ? 1 : (100 / (int)ids.size()));

        if (!ids.empty()) {
            int g = wts[0];
            for (int w : wts) if (w > 0) g = recipe_gcd(g, w);
            if (g <= 0) g = 1;
            int reduced_total = 0;
            std::vector<std::pair<int,int>> tw;
            for (size_t i = 0; i < ids.size() && i < wts.size(); ++i) {
                int idx = to_idx(ids[i]);
                int w   = (wts[i] > 0) ? (wts[i] / g) : 1;
                if (idx >= 0) { tw.push_back({idx, w}); reduced_total += w; }
            }
            return dither_sequence(tw, std::min(reduced_total, kMaxSeqLen));
        }
        return {};
    }

    // Simple ratio — Bresenham-dither component_a/b using ratio_a/ratio_b as weights.
    int ra = std::max(1, mf.ratio_a);
    int rb = std::max(1, mf.ratio_b);
    int g  = recipe_gcd(ra, rb);
    ra /= g; rb /= g;
    int idx_a = to_idx(mf.component_a);
    int idx_b = to_idx(mf.component_b);
    if (idx_a < 0 || idx_b < 0) return {};
    return dither_sequence({{idx_a, ra}, {idx_b, rb}}, std::min(ra + rb, kMaxSeqLen));
}

// ---------------------------------------------------------------------------
// NEOTKO_COLORMIX_TAG — s58: lane distribution helpers (modes 1/2/3) moved to
// SurfaceColorMix.hpp so GCode.cpp can reuse them for PathBlend. See the header
// for the `compute_slot_per_line()` template and its companion helpers.

// Build tool list from a pattern string (e.g. "12", "1221", "123").
// Digits '1'-'4': user 1-based → internal 0-based physical tool index.
// Digits '5'-'9' (use_virtual ON + mgr provided): RECIPE EXPANSION.
//   The digit identifies a virtual MixedFilament by ID; its full recipe is
//   extracted via extract_recipe_tools() and all unique physical tools are
//   appended to the list.  Only ONE virtual digit should be used per pattern —
//   the virtual filament IS the pattern (its recipe defines the tool sequence).
//   No virtual index is ever stored in mm3_per_mm; GCode decode needs no
//   per-layer virtual resolution.
// If fewer than 2 distinct physical tools result → fallback to build_tool_list().
// ---------------------------------------------------------------------------
static std::vector<int> build_tool_list_from_pattern(
    const std::string& pattern,
    const PrintRegionConfig& config,
    const MixedFilamentManager* mgr    = nullptr,
    size_t                      num_physical = 0)
{
    std::vector<int> tools;
    const bool use_virtual = config.interlayer_colormix_use_virtual.value
                             && mgr != nullptr
                             && num_physical > 0;
    for (char c : pattern) {
        if (c >= '1' && c <= '4') {
            // NEOTKO_COLORMIX_TAG — s58: preserve repetitions for physical tools.
            // Previously this branch deduped via std::find, collapsing
            //   "1111111122222222" → [T0,T1] (cycle 2) → fine T0/T1 alternation.
            // Now repetitions widen bands ("1122" = 2-band; "112" ≠ "12"), matching
            // the existing behaviour for virtual MixedFilament digits below
            // ("Append without dedup — repetitions carry the weighting").
            // This is the foundation for upcoming numeric-gradient pattern support.
            // The fallback `unique_tools.size() < 2` check still uses std::set, so it
            // correctly counts uniques regardless of repetitions.
            tools.push_back(static_cast<int>(c - '1'));
        } else if (c >= '5' && c <= '9' && use_virtual) {
            // Virtual MixedFilament: append full recipe sequence (repetitions preserved).
            // The sequence encodes blend ratios: "112233" → [T0,T0,T1,T1,T2,T2] cycles
            // at 33%/33%/33%. ColorMix cycles through the list, so the recipe IS the pattern.
            unsigned int virtual_id = static_cast<unsigned int>(c - '0'); // 1-based
            const MixedFilament* mf = mgr->mixed_filament_from_id(virtual_id, num_physical);
            if (mf) {
                auto recipe = extract_recipe_tools(*mf, num_physical);
                if (NeoDebug::enabled(NeoDebug::COLORMIX)) {
                    std::set<int> uniq(recipe.begin(), recipe.end());
                    std::ostringstream _s;
                    _s << "RECIPE_EXPAND digit='" << c << "' virtual_id=" << virtual_id
                       << " seq_len=" << recipe.size() << " unique=" << uniq.size() << " → [";
                    for (size_t i = 0; i < recipe.size(); ++i) _s << (i?",":"") << "T" << recipe[i];
                    _s << "]";
                    NeoDebug::write(NeoDebug::COLORMIX, _s.str());
                }
                // Append without dedup — repetitions carry the weighting.
                for (int t : recipe) tools.push_back(t);
            }
        }
    }
    // Fallback check: need at least 2 UNIQUE physical tools (repetitions don't count).
    {
        std::set<int> unique_tools(tools.begin(), tools.end());
        if (unique_tools.size() < 2) {
            NEOTKO_LOG(COLORMIX, "PATTERN_FALLBACK pattern=\"" << pattern
                << "\" (unique=" << unique_tools.size() << ") → using legacy tool_a/b/c/d");
            return build_tool_list(config);
        }
    }
    if (NeoDebug::enabled(NeoDebug::COLORMIX)) {
        std::ostringstream _s;
        _s << "PATTERN_USE pattern=\"" << pattern << "\" seq_len=" << tools.size() << " → [";
        for (size_t i = 0; i < tools.size(); ++i) _s << (i?",":"") << "T" << tools[i];
        _s << "]";
        NeoDebug::write(NeoDebug::COLORMIX, _s.str());
    }
    return tools;
}

// ---------------------------------------------------------------------------
// Check if a given extrusion role should be processed given the surface filter.
// surface int: 0=Both, 1=Top only, 2=Penultimate only (kColormixSurface_* constants)
// ---------------------------------------------------------------------------
bool SurfaceColorMix::should_process_role(ExtrusionRole role, int surface)
{
    switch (surface) {
    case kColormixSurface_Top:
        return role == erTopSolidInfill;
    case kColormixSurface_Penultimate:
        return role == erPenultimateInfill;
    case kColormixSurface_Both:
    default:
        return role == erTopSolidInfill || role == erPenultimateInfill;
    }
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// NEOTKO_PROFILE_TAG — Fase D: painted-profile slot resolution.
//
// `dominant_painted_slot_in_z_range` counts, per slot 1..15, the upward-facing
// painted triangles whose max_z lies inside [z_min, z_max] (with a tiny fp
// tolerance). Returns the slot with the highest count, or 0 if none.
//
// Caller passes the layer's *vertical extent* in print-frame coords, NOT a
// (target, tol) pair — this is critical because the mesh's natural top of a
// step typically sits BELOW the layer's print_z (which marks the layer's top
// boundary). e.g. a step ending at mesh z=2.0 belongs to the layer at
// print_z=2.05; querying around 2.05 with a small tolerance misses 2.0.
// By querying the whole layer span [layer_print_z - layer_height, layer_print_z]
// we catch the mesh-top wherever it falls within that slab.
//
// Frames: mesh vertices live in volume-local space; we compose
//   print_frame = po->trafo() * mv->get_matrix() * mesh_vertex
// before comparing Z.
//
// NOTE on `used_states`: we deliberately do NOT gate the scan on
// `data.used_states[slot]` — `set_triangle_from_string` (the 3mf load path)
// does not populate that array, so a freshly loaded .3mf would always read
// "all states unused" and the override would never fire. Iterating all 15
// slots via get_facets() is robust to both fresh-paint and load-from-3mf.
// ---------------------------------------------------------------------------
int SurfaceColorMix::dominant_painted_slot_in_z_range(const PrintObject* po,
                                                       double z_min, double z_max)
{
    if (!po) return 0;
    const ModelObject* mo = po->model_object();
    if (!mo) return 0;

    const Transform3d trafo = po->trafo();
    const double z_tol = 0.02; // fp slack around the layer extent

    int counts[16] = {0};
    bool any_painted = false;

    for (const ModelVolume* mv : mo->volumes) {
        if (!mv || !mv->is_model_part()) continue;
        const Transform3d vt = trafo * mv->get_matrix();
        for (int slot = 1; slot < 16; ++slot) {
            const indexed_triangle_set its = mv->color_mix_paint_facets.get_facets(
                *mv, static_cast<EnforcerBlockerType>(slot));
            if (its.indices.empty()) continue;
            for (const auto& tri : its.indices) {
                const Vec3f& v0f = its.vertices[tri[0]];
                const Vec3f& v1f = its.vertices[tri[1]];
                const Vec3f& v2f = its.vertices[tri[2]];
                const Vec3d v0 = vt * Vec3d(v0f.x(), v0f.y(), v0f.z());
                const Vec3d v1 = vt * Vec3d(v1f.x(), v1f.y(), v1f.z());
                const Vec3d v2 = vt * Vec3d(v2f.x(), v2f.y(), v2f.z());
                const Vec3d e1 = v1 - v0, e2 = v2 - v0;
                const Vec3d n  = e1.cross(e2);
                if (n.z() <= 0.0) continue; // upward-facing only
                const double max_z = std::max({v0.z(), v1.z(), v2.z()});
                if (max_z >= z_min - z_tol && max_z <= z_max + z_tol) {
                    counts[slot]++;
                    any_painted = true;
                }
            }
        }
    }

    if (!any_painted) return 0;
    int best_slot = 0, best_count = 0;
    for (int s = 1; s < 16; ++s)
        if (counts[s] > best_count) { best_count = counts[s]; best_slot = s; }
    return best_slot;
}

// NEOTKO_PROFILE_TAG — Fase 6c: XY footprint of a slot's painted triangles in a
// Z band. Mirrors dominant_painted_slot_in_z_range's scan/frame, but instead of
// counting it projects each qualifying upward triangle to the XY plane (dropping
// Z), scales to clipper coords, and unions them. The result is the mask FASE 2
// uses to clip a painted surface so the sandwich applies ONLY where the user
// painted — the painted shape is preserved instead of flooding the whole top.
ExPolygons SurfaceColorMix::painted_footprint_in_z_range(const PrintObject* po, int slot,
                                                         double z_min, double z_max)
{
    ExPolygons out;
    if (!po || slot <= 0 || slot >= 16) return out;
    const ModelObject* mo = po->model_object();
    if (!mo) return out;

    const Transform3d trafo = po->trafo();
    const double z_tol = 0.02; // same fp slack as the dominant-slot scan
    Polygons tris;             // one CCW triangle polygon per qualifying facet

    for (const ModelVolume* mv : mo->volumes) {
        if (!mv || !mv->is_model_part()) continue;
        const Transform3d vt = trafo * mv->get_matrix();
        const indexed_triangle_set its = mv->color_mix_paint_facets.get_facets(
            *mv, static_cast<EnforcerBlockerType>(slot));
        if (its.indices.empty()) continue;
        for (const auto& tri : its.indices) {
            const Vec3f& v0f = its.vertices[tri[0]];
            const Vec3f& v1f = its.vertices[tri[1]];
            const Vec3f& v2f = its.vertices[tri[2]];
            const Vec3d v0 = vt * Vec3d(v0f.x(), v0f.y(), v0f.z());
            const Vec3d v1 = vt * Vec3d(v1f.x(), v1f.y(), v1f.z());
            const Vec3d v2 = vt * Vec3d(v2f.x(), v2f.y(), v2f.z());
            const Vec3d e1 = v1 - v0, e2 = v2 - v0;
            const Vec3d n  = e1.cross(e2);
            if (n.z() <= 0.0) continue; // upward-facing only
            const double max_z = std::max({v0.z(), v1.z(), v2.z()});
            if (max_z < z_min - z_tol || max_z > z_max + z_tol) continue;
            Polygon p;
            p.points = { Point(scale_(v0.x()), scale_(v0.y())),
                         Point(scale_(v1.x()), scale_(v1.y())),
                         Point(scale_(v2.x()), scale_(v2.y())) };
            if (std::abs(p.area()) < SCALED_EPSILON) continue; // degenerate
            p.make_counter_clockwise();
            tris.push_back(std::move(p));
        }
    }
    if (tris.empty()) return out;
    // Union the overlapping/adjacent triangle projections into clean regions.
    out = union_ex(tris);
    return out;
}

// NEOTKO_PROFILE_TAG — Fase 6c v2: enumerate every painted slot present in the
// Z band. Mirrors dominant_painted_slot_in_z_range's scan but returns the FULL
// set instead of just the winner. Used to handle multiple painted profiles at
// the same Z (twin islands with different profiles each get their own mask).
std::vector<int> SurfaceColorMix::enumerate_painted_slots_in_z_range(
    const PrintObject* po, double z_min, double z_max)
{
    std::vector<int> out;
    if (!po) return out;
    const ModelObject* mo = po->model_object();
    if (!mo) return out;

    const Transform3d trafo = po->trafo();
    const double z_tol = 0.02;
    bool present[16] = {false};

    for (const ModelVolume* mv : mo->volumes) {
        if (!mv || !mv->is_model_part()) continue;
        const Transform3d vt = trafo * mv->get_matrix();
        for (int slot = 1; slot < 16; ++slot) {
            if (present[slot]) continue; // already known
            const indexed_triangle_set its = mv->color_mix_paint_facets.get_facets(
                *mv, static_cast<EnforcerBlockerType>(slot));
            if (its.indices.empty()) continue;
            for (const auto& tri : its.indices) {
                const Vec3f& v0f = its.vertices[tri[0]];
                const Vec3f& v1f = its.vertices[tri[1]];
                const Vec3f& v2f = its.vertices[tri[2]];
                const Vec3d v0 = vt * Vec3d(v0f.x(), v0f.y(), v0f.z());
                const Vec3d v1 = vt * Vec3d(v1f.x(), v1f.y(), v1f.z());
                const Vec3d v2 = vt * Vec3d(v2f.x(), v2f.y(), v2f.z());
                const Vec3d e1 = v1 - v0, e2 = v2 - v0;
                const Vec3d n  = e1.cross(e2);
                if (n.z() <= 0.0) continue;
                const double max_z = std::max({v0.z(), v1.z(), v2.z()});
                if (max_z >= z_min - z_tol && max_z <= z_max + z_tol) {
                    present[slot] = true;
                    break;
                }
            }
        }
    }
    for (int s = 1; s < 16; ++s)
        if (present[s]) out.push_back(s);
    return out;
}

// NEOTKO_PAINT_COEXIST_TAG s91 v1.2 — MMU footprint for sandwich-top suppression.
//
// v1 ORIGINAL: included ALL facet orientations (lateral + bottom + top) so the
// predicate caught any MMU paint whose Z range overlapped the band. INTENT:
// "if any MMU paint is in this z column, MMU owns it."
//
// v1.2 FIX (real-world test exposed): lateral/bottom MMU paint produces
// TRIANGLES whose Z spans the full cube height. Overlapping with a sandwich
// band [9.88, 10.08] is satisfied even when the paint is on the FRONT FACE.
// Worse, projecting the lateral triangle to XY paints almost the entire cube
// footprint (the triangle covers the full face area), so the intersection
// with the top surface is huge → predicate returns GOV → sandwich on TOP gets
// suppressed even though MMU lives on the side.
//
// Fix: mirror the colormix `painted_footprint_in_z_range` filter — keep ONLY
// upward-facing facets (n.z() > 0) whose `max_z` falls in the band. This
// captures MMU paint that actually lives ON the top surface at this layer,
// and ignores lateral MMU. Trade-off: MMU paint on a sloped surface that
// happens to graze the top band may be missed (acceptable — sandwich vs MMU
// arbitration on slopes is a separate problem not in s91 scope).
ExPolygons SurfaceColorMix::mmu_painted_footprint_in_z_range(
    const PrintObject* po, double z_min, double z_max)
{
    ExPolygons out;
    if (!po) return out;
    const ModelObject* mo = po->model_object();
    if (!mo) return out;
    bool any_mm = false;
    for (const ModelVolume* mv : mo->volumes)
        if (mv && mv->is_model_part() && !mv->mmu_segmentation_facets.empty()) {
            any_mm = true; break;
        }
    if (!any_mm) return out;

    const Transform3d trafo = po->trafo();
    const double      z_tol = 0.02;
    Polygons          tris;

    for (const ModelVolume* mv : mo->volumes) {
        if (!mv || !mv->is_model_part()) continue;
        if (mv->mmu_segmentation_facets.empty()) continue;
        const Transform3d vt = trafo * mv->get_matrix();
        for (int slot = 1; slot < 16; ++slot) {
            const indexed_triangle_set its = mv->mmu_segmentation_facets.get_facets(
                *mv, static_cast<EnforcerBlockerType>(slot));
            if (its.indices.empty()) continue;
            for (const auto& tri : its.indices) {
                const Vec3f& v0f = its.vertices[tri[0]];
                const Vec3f& v1f = its.vertices[tri[1]];
                const Vec3f& v2f = its.vertices[tri[2]];
                const Vec3d  v0  = vt * Vec3d(v0f.x(), v0f.y(), v0f.z());
                const Vec3d  v1  = vt * Vec3d(v1f.x(), v1f.y(), v1f.z());
                const Vec3d  v2  = vt * Vec3d(v2f.x(), v2f.y(), v2f.z());
                // s91 v1.2: upward-facing only (drop lateral/bottom MMU).
                const Vec3d e1 = v1 - v0, e2 = v2 - v0;
                const Vec3d n  = e1.cross(e2);
                if (n.z() <= 0.0) continue;
                // s91 v1.2: max_z in band (top-edge facet lives here), not
                // just overlap. A vertical facet spanning the cube has
                // max_z at the cube top — but its n.z() is 0, so it's
                // already rejected above. A roof facet has its max_z in
                // the band where it physically prints.
                const double max_z = std::max({v0.z(), v1.z(), v2.z()});
                if (max_z < z_min - z_tol || max_z > z_max + z_tol) continue;
                Polygon p;
                p.points = { Point(scale_(v0.x()), scale_(v0.y())),
                             Point(scale_(v1.x()), scale_(v1.y())),
                             Point(scale_(v2.x()), scale_(v2.y())) };
                if (std::abs(p.area()) < SCALED_EPSILON) continue;
                p.make_counter_clockwise();
                tris.push_back(std::move(p));
            }
        }
    }
    if (tris.empty()) return out;
    out = union_ex(tris);
    return out;
}

// NEOTKO_PAINT_COEXIST_TAG s91 — single source of truth predicate.
// Consulted identically from SurfaceColorMix::assign_and_group_tools (per-EEC),
// Fill.cpp surface_fill loop (per surface_fill piece), and
// ToolOrdering::collect_extruders (per LayerRegion top/penu surfaces).
// Any divergence between these 3 callsites = wipe-tower divergence = crash.
bool SurfaceColorMix::mmu_governs_xy(
    const PrintObject* po,
    const ExPolygons& surface_xy,
    double z_min, double z_max)
{
    if (!po || surface_xy.empty()) return false;
    const ModelObject* mo = po->model_object();
    if (!mo) return false;
    bool any_mm = false;
    for (const ModelVolume* mv : mo->volumes)
        if (mv && mv->is_model_part() && !mv->mmu_segmentation_facets.empty()) {
            any_mm = true; break;
        }
    if (!any_mm) return false;

    const ExPolygons fp = mmu_painted_footprint_in_z_range(po, z_min, z_max);
    if (fp.empty()) {
        NEOTKO_LOG(COLORMIX, "s91/coexist mmu_governs_xy z=[" << z_min << ","
            << z_max << "] fp=empty → false");
        return false;
    }
    ExPolygons inter = intersection_ex(surface_xy, fp);
    if (inter.empty()) {
        NEOTKO_LOG(COLORMIX, "s91/coexist mmu_governs_xy z=[" << z_min << ","
            << z_max << "] inter=empty → false");
        return false;
    }
    // s91 v1.3 — coverage-fraction threshold (not absolute area).
    //
    // WHY: when MMU paint maps to the SAME extruder as the natural one
    // (e.g. user paints slot=1 on a cube whose default is also T0), Slic3r's
    // MMU partitioning DOES NOT split the LayerRegion — there's no extruder
    // change to honor. The full top remains ONE region; FILL sees one piece
    // covering the entire top. A small MMU "paint" patch (e.g. 7.9 mm² of
    // 100 mm²) would falsely register as governance under an absolute
    // threshold and suppress sandwich on the whole top — even though MMU
    // physically owns nothing (same extruder = no real partition).
    //
    // When MMU paint maps to a DIFFERENT extruder, partitioning splits the
    // region into MMU-owned and natural sub-regions; the natural region's
    // piece XY is disjoint from MMU XY (~0 intersection → FREE), and the
    // MMU region's piece is fully covered by MMU XY (~100% → GOV).
    //
    // Coverage > 50% strikes the balance: small MMU patches on shared XY
    // don't fight sandwich; true MMU partitions still get fully suppressed.
    double inter_a = 0.0;
    for (const auto& e : inter) inter_a += std::abs(e.area());
    double piece_a = 0.0;
    for (const auto& e : surface_xy) piece_a += std::abs(e.area());
    // Trivial-area guard (still reject sub-mm² slivers as a sanity floor).
    const double trivial_thr = scaled<double>(0.01) * scaled<double>(0.01);
    if (inter_a <= trivial_thr) {
        NEOTKO_LOG(COLORMIX, "s91/coexist mmu_governs_xy z=[" << z_min << ","
            << z_max << "] inter_area=" << inter_a
            << " ≤ trivial_thr=" << trivial_thr << " → no");
        return false;
    }
    const double frac = (piece_a > 0.0) ? inter_a / piece_a : 0.0;
    const double cov_thr = 0.5; // require MMU to own >50% of the piece
    const bool gov = frac > cov_thr;
    NEOTKO_LOG(COLORMIX, "s91/coexist mmu_governs_xy z=[" << z_min << ","
        << z_max << "] inter=" << inter_a << " piece=" << piece_a
        << " frac=" << frac << " cov_thr=" << cov_thr
        << " → " << (gov ? "GOV" : "no"));
    return gov;
}

bool SurfaceColorMix::mmu_governs_surface(
    const PrintObject* po, const Surface& surface,
    double z_min, double z_max)
{
    if (surface.expolygon.empty()) return false;
    ExPolygons one; one.push_back(surface.expolygon);
    return mmu_governs_xy(po, one, z_min, z_max);
}

// Resolve the SurfaceEffectProfile id for a painted slot on the print's model.
// Slot tables live per-ModelVolume; we pick the first model_part with a
// non-zero entry at that slot (the gizmo keeps them consistent across volumes
// of the same object).
int SurfaceColorMix::profile_id_for_slot(const PrintObject* po, int slot)
{
    if (!po || slot <= 0 || slot >= 16) return 0;
    const ModelObject* mo = po->model_object();
    if (!mo) return 0;
    for (const ModelVolume* mv : mo->volumes) {
        if (!mv || !mv->is_model_part()) continue;
        if (mv->colormix_slot_to_profile_id[slot] != 0)
            return mv->colormix_slot_to_profile_id[slot];
    }
    return 0;
}

// NEOTKO_PROFILE_TAG — true if any model_part volume has at least one slot
// (1..15) mapped to a profile id. Flips the slicer into painter mode.
bool SurfaceColorMix::object_has_any_colormix_paint(const ModelObject* mo)
{
    if (!mo) return false;
    for (const ModelVolume* mv : mo->volumes) {
        if (!mv || !mv->is_model_part()) continue;
        for (int s = 1; s < 16; ++s)
            if (mv->colormix_slot_to_profile_id[s] != 0)
                return true;
    }
    return false;
}

// NEOTKO_PROFILE_TAG — Penu role autonomy detection (s66 polish).
bool SurfaceColorMix::object_painter_wants_penu(const ModelObject* mo)
{
    if (!mo) return false;
    auto& mgr = Slic3r::SurfaceEffectProfileManager::get();
    std::set<int> profile_ids_seen;
    for (const ModelVolume* mv : mo->volumes) {
        if (!mv || !mv->is_model_part()) continue;
        for (int s = 1; s < 16; ++s) {
            const int pid = mv->colormix_slot_to_profile_id[s];
            if (pid <= 0) continue;
            if (!profile_ids_seen.insert(pid).second) continue;
            const SurfaceEffectProfile* p = mgr.find(pid);
            if (!p) continue;
            // MultiPass — penu enabled?
            if (p->multipass.present) {
                auto it = p->multipass.kv.find("penultimate_multipass_enabled");
                if (it != p->multipass.kv.end() &&
                    (it->second == "1" || it->second == "true"))
                    return true;
            }
            // ColorMix — surface 0=Both / 2=Penu only → wants penu.
            if (p->colormix.present) {
                auto it = p->colormix.kv.find("interlayer_colormix_surface");
                if (it != p->colormix.kv.end()) {
                    const int v = std::atoi(it->second.c_str());
                    if (v == 0 || v == 2) return true;
                }
            }
            // PathBlend — same surface enum semantics.
            if (p->pathblend.present) {
                auto it = p->pathblend.kv.find("pathblend_surface");
                if (it != p->pathblend.kv.end()) {
                    const int v = std::atoi(it->second.c_str());
                    if (v == 0 || v == 2) return true;
                }
            }
        }
    }
    return false;
}

// NEOTKO_PROFILE_TAG — derive the 1-based tool list for a given painted
// profile + role. This MUST stay in sync with the gv-build path in
// `assign_and_group_tools` so that ToolOrdering registers exactly the tools
// the SLICE will end up assigning (otherwise the wipe-tower plan diverges
// from runtime and we get the "unexpected toolchange" mismatch error).
//
// Source of truth — payload keys per role:
//   * mode / tool_a..d / band_count_a..d: prefixed (`` or `_penu_`)
//   * pattern strings: NOT prefixed — `pattern_top` / `pattern_penultimate`
//
// Behavior mirrors SurfaceColorMix.cpp gv consumption + ToolOrdering.cpp
// `tools_for_role` + `parse_colormix_pattern_1based`.
std::vector<unsigned int> SurfaceColorMix::painted_profile_tools_1based(
    const SurfaceEffectProfile& p, bool top_role)
{
    std::vector<unsigned int> out;
    if (!p.colormix.present) return out;

    const auto& kv = p.colormix.kv;
    const std::string prefix = top_role
        ? std::string("interlayer_colormix_")
        : std::string("interlayer_colormix_penu_");

    auto kv_get = [&](const std::string& full_key) -> std::string {
        auto it = kv.find(full_key);
        return it == kv.end() ? std::string() : it->second;
    };
    auto get_int = [&](const char* base, int dflt) -> int {
        const std::string s = kv_get(prefix + base);
        if (s.empty()) return dflt;
        try { return std::stoi(s); } catch (...) { return dflt; }
    };

    const int mode    = get_int("mode",            0);
    const int tool_a  = get_int("tool_a",          0);
    const int tool_b  = get_int("tool_b",          1);
    const int tool_c  = get_int("tool_c",         -1);
    const int tool_d  = get_int("tool_d",         -1);
    const int band_a  = get_int("band_count_a",    0);
    const int band_b  = get_int("band_count_b",    0);
    const int band_c  = get_int("band_count_c",    0);
    const int band_d  = get_int("band_count_d",    0);

    auto add_phys = [&](int t) {
        if (t < 0) return;
        unsigned int u = static_cast<unsigned int>(t + 1);
        if (std::find(out.begin(), out.end(), u) == out.end())
            out.push_back(u);
    };

    if (mode == 1) {                     // Linear 2-color
        if (tool_a >= 0 && tool_b >= 0 && tool_a != tool_b) {
            add_phys(tool_a); add_phys(tool_b);
            return out;
        }
        // else fall through to legacy
    } else if (mode == 2) {              // Linear 3-color
        if (tool_a >= 0 && tool_b >= 0 && tool_c >= 0
            && (tool_a != tool_b || tool_b != tool_c)) {
            add_phys(tool_a); add_phys(tool_b); add_phys(tool_c);
            return out;
        }
    } else if (mode == 3) {              // Custom bands
        if (band_a > 0 && tool_a >= 0) add_phys(tool_a);
        if (band_b > 0 && tool_b >= 0) add_phys(tool_b);
        if (band_c > 0 && tool_c >= 0) add_phys(tool_c);
        if (band_d > 0 && tool_d >= 0) add_phys(tool_d);
        if (out.size() >= 2) return out;
        out.clear();
        // fall through to legacy
    }

    // mode == 0 (or fallback): parse the pattern string for this role, then
    // fall back to tool_a/b/c/d if fewer than 2 distinct physical tools.
    const std::string pattern = kv_get(top_role
        ? std::string("interlayer_colormix_pattern_top")
        : std::string("interlayer_colormix_pattern_penultimate"));
    for (char c : pattern)
        if (c >= '1' && c <= '4')
            add_phys(static_cast<int>(c - '1'));
    if (out.size() >= 2) return out;

    // Legacy A/B/C/D fallback.
    out.clear();
    add_phys(tool_a);
    add_phys(tool_b);
    if (tool_c >= 0) add_phys(tool_c);
    if (tool_d >= 0) add_phys(tool_d);
    return out;
}

int SurfaceColorMix::assign_and_group_tools(
    ExtrusionEntityCollection& fills,
    const PrintRegionConfig& config,
    ExtrusionRole /*role — detected internally per path*/,
    int layer_idx,
    bool allow_top,
    bool allow_penu,
    const MixedFilamentManager* mgr,
    size_t num_physical,
    const PrintObject* print_object,
    double layer_print_z,
    double layer_height
) {
    NEOTKO_LOG(COLORMIX, "ENTRY layer=" << layer_idx
        << " enabled=" << config.interlayer_colormix_enabled.value
        << " fills_size=" << fills.entities.size());

    // NEOTKO_PROFILE_TAG — Fase D (final design): painter-mode takeover.
    //
    // If the object has ANY painted slot (any volume's colormix_slot_to_profile_id
    // is non-zero), we enter PAINTER MODE for this object:
    //   * preset's interlayer_colormix_enabled/surface/zone/filament_filter
    //     are IGNORED — the painter decides everything
    //   * a layer/role only gets colormix if a painted profile resolves there
    //   * the profile's own values (mode, pct, easing, tools, pattern, …) drive
    //     the effect for that fill
    //
    // Otherwise (no paint anywhere on the object) we run PRESET MODE, which is
    // the original pipeline — the preset controls everything as before.
    //
    // ToolOrdering mirrors the same painter_mode_obj logic so its tool list
    // registration matches the SLICE output. They MUST stay in sync; any
    // divergence triggers a wipe-tower "unexpected toolchange" crash.
    const ModelObject* model_object =
        print_object ? print_object->model_object() : nullptr;

    // NEOTKO_PAINT_COEXIST_TAG s91 — per-surface MMU governance (camino 3).
    // Replaces the global is_mm_painted() short-circuit. Each fill EEC checks
    // MMU footprint at its bbox below; only EECs whose XY is governed by MMU
    // paint at this layer's slab are skipped. Unpainted surfaces of a
    // partially-MMU object now get sandwich/ColorMix normally.
    const bool _s91_obj_has_mmu_paint =
        (model_object && model_object->is_mm_painted());
    const double _s91_z_layer_min = (layer_height > 0.0)
        ? layer_print_z - layer_height : layer_print_z;
    const double _s91_z_layer_max = layer_print_z;
    if (_s91_obj_has_mmu_paint)
        NEOTKO_LOG(COLORMIX, "s91/coexist SCM ENTRY layer=" << layer_idx
            << " obj_has_mmu=1 z=[" << _s91_z_layer_min << "," << _s91_z_layer_max
            << "] — per-EEC governance active (was global skip pre-s91)");

    const bool painter_mode_obj = object_has_any_colormix_paint(model_object);
    const SurfaceEffectProfile* painted_top_profile  = nullptr;
    const SurfaceEffectProfile* painted_penu_profile = nullptr;
    if (print_object && layer_height > 0.0) {
        // NEOTKO_PROFILE_TAG — Fase D: query the layer's vertical EXTENT, not
        // a single Z plane. The slicer treats the layer whose print_z is the
        // first ≥ mesh_top as the "top surface" layer — so for a step ending
        // at mesh z=2.0 inside layer L with print_z=2.05 and height=0.2, the
        // painted triangle's max_z=2.0 lives inside L's slab [1.85, 2.05].
        //   top role  at L: paint inside this layer's slab
        //                   → [print_z - height, print_z]
        //   penu role at L: paint inside the slab ONE LAYER ABOVE
        //                   → [print_z, print_z + height]
        const double z_top_min  = layer_print_z - layer_height;
        const double z_top_max  = layer_print_z;
        const double z_penu_min = layer_print_z;
        const double z_penu_max = layer_print_z + layer_height;
        const int top_slot  = dominant_painted_slot_in_z_range(print_object, z_top_min,  z_top_max);
        const int penu_slot = dominant_painted_slot_in_z_range(print_object, z_penu_min, z_penu_max);
        if (const int pid = profile_id_for_slot(print_object, top_slot); pid)
            painted_top_profile = SurfaceEffectProfileManager::get().find(pid);
        if (const int pid = profile_id_for_slot(print_object, penu_slot); pid)
            painted_penu_profile = SurfaceEffectProfileManager::get().find(pid);
        if (top_slot || penu_slot)
            NEOTKO_LOG(PROFILE, "SLICE layer=" << layer_idx
                << " z=" << layer_print_z << " h=" << layer_height
                << " painter_mode=" << (painter_mode_obj ? "1" : "0")
                << " top_range=[" << z_top_min << "," << z_top_max << "]"
                << " top_slot=" << top_slot << " penu_slot=" << penu_slot
                << " top_profile=" << (painted_top_profile ? painted_top_profile->name : "<none>")
                << " penu_profile=" << (painted_penu_profile ? painted_penu_profile->name : "<none>"));
    }

    // NEOTKO_PROFILE_TAG — Fase D: painter-mode bypasses preset enable gate.
    // In painter mode we still proceed even with enabled=false; the per-sub
    // loop below filters out layers/roles that don't have a painted profile.
    // In preset mode the original gate is preserved.
    if (!painter_mode_obj && !config.interlayer_colormix_enabled.value)
        return 0;

    const double min_length_mm = config.interlayer_colormix_min_length.value;
    const int surface = config.interlayer_colormix_surface.value;

    bool any_modified    = false;
    bool any_unsplittable = false;

    for (auto* top_entity : fills.entities) {
        ExtrusionEntityCollection* sub = dynamic_cast<ExtrusionEntityCollection*>(top_entity);
        if (!sub || sub->entities.empty()) continue;

        // NEOTKO_PAINT_COEXIST_TAG s91 — per-EEC MMU governance.
        // If this object has MMU paint anywhere, test the EEC's bbox against
        // the MMU footprint at this layer's slab. If MMU governs the XY, this
        // EEC is owned by MMU segmentation — skip ColorMix for it. Other EECs
        // in this fills collection (non-MMU regions of the same object) keep
        // going normally. Bbox is a conservative first-pass; if false positives
        // show up in concave geometries we can upgrade to real polyline proj.
        if (_s91_obj_has_mmu_paint) {
            Points _eec_pts;
            sub->collect_points(_eec_pts);
            if (!_eec_pts.empty()) {
                BoundingBox bb(_eec_pts);
                ExPolygons _eec_xy;
                Polygon poly;
                poly.points = {
                    Point(bb.min.x(), bb.min.y()),
                    Point(bb.max.x(), bb.min.y()),
                    Point(bb.max.x(), bb.max.y()),
                    Point(bb.min.x(), bb.max.y()),
                };
                ExPolygon ep; ep.contour = std::move(poly);
                _eec_xy.emplace_back(std::move(ep));
                if (mmu_governs_xy(print_object, _eec_xy,
                                   _s91_z_layer_min, _s91_z_layer_max)) {
                    NEOTKO_LOG(COLORMIX, "s91/coexist MMU_GOVERNS site=SCM"
                        << " layer=" << layer_idx
                        << " bb=[" << bb.min.x() << "," << bb.min.y() << ".."
                        << bb.max.x() << "," << bb.max.y() << "]"
                        << " → skip EEC (MMU owns this XY)");
                    continue;
                }
            }
        }

        // Skip if already colormix-encoded (mm3_per_mm >= 10.0)
        {
            bool already_encoded = false;
            for (const auto* e : sub->entities) {
                if (const auto* p = dynamic_cast<const ExtrusionPath*>(e))
                    if (p->mm3_per_mm >= 10.0) { already_encoded = true; break; }
            }
            if (already_encoded) continue;
        }

        // Find first ExtrusionPath in sub — used for role/attrs and single-path detection.
        const ExtrusionPath* first_path = nullptr;
        int n_paths = 0;
        for (auto* e : sub->entities) {
            if (auto* p = dynamic_cast<const ExtrusionPath*>(e)) {
                if (!first_path) first_path = p;
                ++n_paths;
            }
        }
        if (!first_path) continue;

        // NEOTKO_PROFILE_TAG — Fase D (final): split painter / preset modes.
        const bool gv_is_top_role = (first_path->role() == erTopSolidInfill);
        const SurfaceEffectProfile* eff_profile =
            gv_is_top_role ? painted_top_profile : painted_penu_profile;
        const bool painted_override =
            eff_profile && eff_profile->colormix.present;

        if (painter_mode_obj) {
            // Painter mode: only process top/penu roles AND only if this layer
            // has a painted profile for the role. The painter decides where —
            // preset's surface/zone/filter gates do not apply.
            const ExtrusionRole r = first_path->role();
            if (r != erTopSolidInfill && r != erPenultimateInfill) continue;
            if (!painted_override) continue;
        } else {
            // Preset mode (original gates).
            if (!should_process_role(first_path->role(), surface)) continue;
            if (!allow_top  && first_path->role() == erTopSolidInfill)    continue;
            if (!allow_penu && first_path->role() == erPenultimateInfill)  continue;
        }

        // NEOTKO_COLORMIX_TAG — s61: per-role gradient view.
        // Pick the top-role or penultimate-role config keys based on the actual
        // ExtrusionRole of this surface. The dialog edits each set
        // independently; out of the box the defaults match so old presets
        // behave the same on both roles.
        // (gv_is_top_role already declared above, before the role-filter gates.)
        struct GV {
            int    cm_mode, pct_a, pct_b, easing, min_lines;
            double gamma, overlap;
            bool   invert;
            int    band_a, band_b, band_c, band_d;
            int    tool_a, tool_b, tool_c, tool_d;
            int    repetitions;  // NEOTKO_COLORMIX_TAG — s80: repeat the gradient N times
        };
        GV gv;
        if (gv_is_top_role) {
            gv.cm_mode   = config.interlayer_colormix_mode.value;
            gv.pct_a     = config.interlayer_colormix_pct_a.value;
            gv.pct_b     = config.interlayer_colormix_pct_b.value;
            gv.easing    = config.interlayer_colormix_easing.value;
            gv.gamma     = config.interlayer_colormix_gamma.value;
            gv.min_lines = config.interlayer_colormix_min_surface_lines.value;
            gv.overlap   = config.interlayer_colormix_overlap.value;
            gv.invert    = config.interlayer_colormix_invert.value;
            gv.band_a    = config.interlayer_colormix_band_count_a.value;
            gv.band_b    = config.interlayer_colormix_band_count_b.value;
            gv.band_c    = config.interlayer_colormix_band_count_c.value;
            gv.band_d    = config.interlayer_colormix_band_count_d.value;
            gv.tool_a    = config.interlayer_colormix_tool_a.value;
            gv.tool_b    = config.interlayer_colormix_tool_b.value;
            gv.tool_c    = config.interlayer_colormix_tool_c.value;
            gv.tool_d    = config.interlayer_colormix_tool_d.value;
            gv.repetitions = config.interlayer_colormix_repetitions.value;
        } else {
            gv.cm_mode   = config.interlayer_colormix_penu_mode.value;
            gv.pct_a     = config.interlayer_colormix_penu_pct_a.value;
            gv.pct_b     = config.interlayer_colormix_penu_pct_b.value;
            gv.easing    = config.interlayer_colormix_penu_easing.value;
            gv.gamma     = config.interlayer_colormix_penu_gamma.value;
            gv.min_lines = config.interlayer_colormix_penu_min_surface_lines.value;
            gv.overlap   = config.interlayer_colormix_penu_overlap.value;
            gv.invert    = config.interlayer_colormix_penu_invert.value;
            gv.band_a    = config.interlayer_colormix_penu_band_count_a.value;
            gv.band_b    = config.interlayer_colormix_penu_band_count_b.value;
            gv.band_c    = config.interlayer_colormix_penu_band_count_c.value;
            gv.band_d    = config.interlayer_colormix_penu_band_count_d.value;
            gv.tool_a    = config.interlayer_colormix_penu_tool_a.value;
            gv.tool_b    = config.interlayer_colormix_penu_tool_b.value;
            gv.tool_c    = config.interlayer_colormix_penu_tool_c.value;
            gv.tool_d    = config.interlayer_colormix_penu_tool_d.value;
            gv.repetitions = config.interlayer_colormix_penu_repetitions.value;
        }

        // NEOTKO_PROFILE_TAG — Fase D: painted-profile override.
        // The profile's ColorMix payload was snapshot-taken with the full key
        // set (top + _penu_). We pick the matching subset for this role and
        // overlay its values on top of the preset-loaded gv.
        if (painted_override) {
            const auto& kv = eff_profile->colormix.kv;
            const std::string prefix = gv_is_top_role
                ? std::string("interlayer_colormix_")
                : std::string("interlayer_colormix_penu_");
            auto get_int = [&](const char* base, int dflt) -> int {
                auto it = kv.find(prefix + base);
                if (it == kv.end()) return dflt;
                try { return std::stoi(it->second); } catch (...) { return dflt; }
            };
            auto get_dbl = [&](const char* base, double dflt) -> double {
                auto it = kv.find(prefix + base);
                if (it == kv.end()) return dflt;
                try { return std::stod(it->second); } catch (...) { return dflt; }
            };
            auto get_bool = [&](const char* base, bool dflt) -> bool {
                auto it = kv.find(prefix + base);
                if (it == kv.end()) return dflt;
                return (it->second == "1" || it->second == "true");
            };
            gv.cm_mode   = get_int ("mode",              gv.cm_mode);
            gv.pct_a     = get_int ("pct_a",             gv.pct_a);
            gv.pct_b     = get_int ("pct_b",             gv.pct_b);
            gv.easing    = get_int ("easing",            gv.easing);
            gv.gamma     = get_dbl ("gamma",             gv.gamma);
            gv.min_lines = get_int ("min_surface_lines", gv.min_lines);
            gv.overlap   = get_dbl ("overlap",           gv.overlap);
            gv.invert    = get_bool("invert",            gv.invert);
            gv.band_a    = get_int ("band_count_a",      gv.band_a);
            gv.band_b    = get_int ("band_count_b",      gv.band_b);
            gv.band_c    = get_int ("band_count_c",      gv.band_c);
            gv.band_d    = get_int ("band_count_d",      gv.band_d);
            gv.tool_a    = get_int ("tool_a",            gv.tool_a);
            gv.tool_b    = get_int ("tool_b",            gv.tool_b);
            gv.tool_c    = get_int ("tool_c",            gv.tool_c);
            gv.tool_d    = get_int ("tool_d",            gv.tool_d);
            gv.repetitions = get_int ("repetitions",     gv.repetitions);
            NEOTKO_LOG(PROFILE, "OVERRIDE layer=" << layer_idx
                << " role=" << (gv_is_top_role ? "Top" : "Penu")
                << " profile='" << eff_profile->name << "' (id=" << eff_profile->id << ")"
                << " mode=" << gv.cm_mode << " pct_a=" << gv.pct_a
                << " pct_b=" << gv.pct_b << " easing=" << gv.easing
                << " tools=[" << gv.tool_a << "," << gv.tool_b
                << "," << gv.tool_c << "," << gv.tool_d << "]"
                << " bands=[" << gv.band_a << "," << gv.band_b
                << "," << gv.band_c << "," << gv.band_d << "]");
        }

        // Resolve tool list from role-specific pattern (fallback to legacy slots if invalid)
        // NEOTKO_COLORMIX_TAG — s60: mode-aware tool resolution.
        // mode=0 (legacy)     → parse the pattern string as before.
        // mode=1 (Linear2)    → preflight {tool_a, tool_b}; dither post-raw_lines.
        // mode=2 (Linear3)    → preflight {tool_a, tool_b, tool_c}; dither post-raw_lines.
        // mode=3 (CustomBands)→ preflight the non-zero-count tools; bands post-raw_lines.
        // For modes 1-3 we only need a "preflight" tools[] (at least 2 entries)
        // to pass the `tools.size() < 2` guard. The per-line decisions are
        // computed AFTER raw_lines is known.
        std::vector<int> tools;
        const int cm_mode = gv.cm_mode;
        auto fallback_to_pattern_string = [&]() {
            const std::string& pattern_str = gv_is_top_role
                ? config.interlayer_colormix_pattern_top.value
                : config.interlayer_colormix_pattern_penultimate.value;
            tools = build_tool_list_from_pattern(pattern_str, config, mgr, num_physical);
        };

        // NEOTKO_PROFILE_TAG — Fase D (final): in painter mode the painted
        // profile is the single source of truth for the tool list. We must
        // use the SAME helper that ToolOrdering uses (`painted_profile_tools_1based`)
        // so the registered tools match what SLICE actually consumes — otherwise
        // the legacy fallback path (`build_tool_list(config)`) reads the
        // preset's tool_a/b/c/d which can be different from the profile's
        // (e.g., preset has [0,1,2,3] but profile has [0,1,-1,-1] → 4 vs 2
        // tools → wipe-tower MISMATCH crash).
        if (painted_override) {
            const auto tools_1b = painted_profile_tools_1based(*eff_profile, gv_is_top_role);
            for (auto t : tools_1b)
                if (t > 0) tools.push_back(int(t) - 1); // back to 0-based for gv path
        } else if (cm_mode == 1) {
            if (gv.tool_a >= 0 && gv.tool_b >= 0 && gv.tool_a != gv.tool_b) {
                tools.push_back(gv.tool_a);
                tools.push_back(gv.tool_b);
            } else fallback_to_pattern_string();
        } else if (cm_mode == 2) {
            // For Linear3 we need at least 2 distinct tools; tool_c may equal a/b
            // (effectively collapses to a 2-stop ramp at one end).
            if (gv.tool_a >= 0 && gv.tool_b >= 0 && gv.tool_c >= 0
                && (gv.tool_a != gv.tool_b || gv.tool_b != gv.tool_c)) {
                tools.push_back(gv.tool_a);
                tools.push_back(gv.tool_b);
                tools.push_back(gv.tool_c);
            } else fallback_to_pattern_string();
        } else if (cm_mode == 3) {
            // NEOTKO_COLORMIX_TAG — s60: tool_c/_d default to -1 ("off") in the
            // legacy config. Treat a negative tool index as "skip this slot"
            // even if a band count is configured for it — otherwise the slot
            // silently encoded T0 and the user saw "C/D didn't apply".
            if (gv.band_a > 0 && gv.tool_a >= 0) tools.push_back(gv.tool_a);
            if (gv.band_b > 0 && gv.tool_b >= 0) tools.push_back(gv.tool_b);
            if (gv.band_c > 0 && gv.tool_c >= 0) tools.push_back(gv.tool_c);
            if (gv.band_d > 0 && gv.tool_d >= 0) tools.push_back(gv.tool_d);
            if (tools.size() < 2) fallback_to_pattern_string();
        } else {
            fallback_to_pattern_string();
        }
        if (tools.size() < 2) continue;

        // Collect lines:
        //   n_paths > 1 → Monotonic/MonotonicLine: sub already has one ExtrusionPath per line.
        //   n_paths == 1 → Rectilinear: single zig-zag path, split at direction changes.
        // Each entry: (polyline, proto attributes source)
        struct RawLine { Polyline pl; ExtrusionRole role; double mm3; float width; float height; };
        std::vector<RawLine> raw_lines;

        if (n_paths > 1) {
            // Monotonic case: iterate all paths directly
            NEOTKO_LOG(COLORMIX, "MONOTONIC_MODE layer=" << layer_idx
                << " n_paths=" << n_paths);
            for (auto* e : sub->entities) {
                auto* p = dynamic_cast<ExtrusionPath*>(e);
                if (!p) continue;
                double len_mm = static_cast<double>(p->polyline.length()) / 1e6;
                if (len_mm < min_length_mm) continue;
                raw_lines.push_back({ p->polyline, p->role(), p->mm3_per_mm, p->width, p->height });
            }
        } else {
            // Rectilinear case: split the single zig-zag
            std::vector<Polyline> split = split_path_into_lines(*first_path);
            if (split.size() < 2) {
                any_unsplittable = true;
                continue;
            }
            for (auto& pl : split) {
                double len_mm = static_cast<double>(pl.length()) / 1e6;
                if (len_mm < min_length_mm) continue;
                raw_lines.push_back({ std::move(pl), first_path->role(),
                    first_path->mm3_per_mm, first_path->width, first_path->height });
            }
        }

        NEOTKO_LOG(COLORMIX, "  RAW_LINES layer=" << layer_idx
            << " collected=" << raw_lines.size() << "/" << n_paths
            << " min_len=" << min_length_mm << "mm");
        if (raw_lines.size() < 2) {
            any_unsplittable = true;
            continue;
        }

        // NEOTKO_COLORMIX_TAG — s60: build per-line tool sequence for modes 1-3.
        // We do this AFTER raw_lines is known so the sequence length matches
        // the actual line count of THIS surface. Multi-surface objects get
        // proportional gradients per island automatically — small surfaces
        // with few lines get a coarser but still balanced sequence.
        //
        // min_surface_lines guard: tiny surfaces fall back to single-tool (A)
        // rather than show a degenerate 1-of-3 split. Set to 0 to disable.
        //
        // Replacing `tools` with a length == raw_lines.size() vector means
        // slot_per_line[i] = i below — each line has its own decision. The
        // lane_mode (GeoSort/LaneQuant/DirCluster) still maps geometric line
        // index → position in the sequence → the gradient axis follows the
        // chosen geometry, not the emission order.
        if (cm_mode >= 1 && cm_mode <= 3) {
            // NEOTKO_COLORMIX_TAG — s61 BUG FIX: route ALL dither parameters
            // through the per-role `gv` view. Previously these were read with
            // `config.interlayer_colormix_*` directly which always returned
            // the TOP role values regardless of the actual surface role →
            // Penultimate surfaces silently used Top's pct, easing, gamma,
            // overlap, band counts. With this fix Top and Penu are truly
            // independent end-to-end.
            const int min_lines = gv.min_lines;
            const int n         = static_cast<int>(raw_lines.size());
            const int easing    = gv.easing;
            const double gamma  = gv.gamma;
            // NEOTKO_COLORMIX_TAG — s80: gradient repetitions. Build the dither
            // over a 1/reps slice of the lines (build_n), then tile it `reps`
            // times to fill all n lines → `reps` identical repeated gradients.
            // Surface analysis (line count, lane mode) is unchanged: the lane
            // mapping below still spreads the tiled sequence along the geometry.
            const int reps      = std::max(1, gv.repetitions);
            const int build_n   = (reps > 1) ? std::max(2, (n + reps - 1) / reps) : n;
            if (min_lines > 0 && n < min_lines) {
                // Fall back to single tool (Tool A) for tiny surfaces.
                tools.assign(static_cast<size_t>(n), gv.tool_a);
                NEOTKO_LOG(COLORMIX, "DITHER_MIN_LINES_FALLBACK layer=" << layer_idx
                    << " role=" << (gv_is_top_role ? "Top" : "Penu")
                    << " n=" << n << " < min=" << min_lines << " → all T" << gv.tool_a);
            } else if (cm_mode == 1 && tools.size() == 2) {
                const int t_a   = tools[0];
                const int t_b   = tools[1];
                const int pct_a = gv.pct_a;
                tools = build_dithered_tools_2color(build_n, t_a, t_b, pct_a, easing, gamma);
                if (NeoDebug::enabled(NeoDebug::COLORMIX)) {
                    int count_a = 0, count_b = 0;
                    for (int t : tools) (t == t_a ? count_a : count_b)++;
                    NEOTKO_LOG(COLORMIX, "DITHER_2COLOR layer=" << layer_idx
                        << " role=" << (gv_is_top_role ? "Top" : "Penu")
                        << " n=" << tools.size()
                        << " T" << t_a << "=" << count_a
                        << " T" << t_b << "=" << count_b
                        << " pct_a=" << pct_a << "% easing=" << easing);
                }
            } else if (cm_mode == 2 && tools.size() == 3) {
                const int t_a   = tools[0];
                const int t_b   = tools[1];
                const int t_c   = tools[2];
                const int pct_a = gv.pct_a;
                const int pct_b = gv.pct_b;
                const double overlap = gv.overlap;
                tools = build_dithered_tools_3color(build_n, t_a, t_b, t_c, pct_a, pct_b,
                                                    easing, gamma, overlap);
                if (NeoDebug::enabled(NeoDebug::COLORMIX)) {
                    int ca = 0, cb = 0, cc = 0;
                    for (int t : tools) { if (t == t_a) ca++; else if (t == t_b) cb++; else if (t == t_c) cc++; }
                    NEOTKO_LOG(COLORMIX, "DITHER_3COLOR layer=" << layer_idx
                        << " role=" << (gv_is_top_role ? "Top" : "Penu")
                        << " n=" << tools.size()
                        << " T" << t_a << "=" << ca
                        << " T" << t_b << "=" << cb
                        << " T" << t_c << "=" << cc
                        << " pct_a=" << pct_a << "% pct_b=" << pct_b
                        << "% easing=" << easing << " overlap=" << overlap);
                }
            } else if (cm_mode == 3) {
                // Custom bands: ignore easing (hard blocks by definition).
                tools = build_custom_bands(build_n,
                    gv.tool_a, gv.band_a,
                    gv.tool_b, gv.band_b,
                    gv.tool_c, gv.band_c,
                    gv.tool_d, gv.band_d);
                if (NeoDebug::enabled(NeoDebug::COLORMIX)) {
                    NEOTKO_LOG(COLORMIX, "CUSTOM_BANDS layer=" << layer_idx
                        << " role=" << (gv_is_top_role ? "Top" : "Penu")
                        << " n=" << tools.size()
                        << " cycle=[T" << gv.tool_a << "x" << gv.band_a
                        << ", T" << gv.tool_b << "x" << gv.band_b
                        << ", T" << gv.tool_c << "x" << gv.band_c
                        << ", T" << gv.tool_d << "x" << gv.band_d << "]");
                }
            }

            // NEOTKO_COLORMIX_TAG — s80: tile the built period to fill all lines.
            // build_n == n when reps == 1 (period == full → tiling is a no-op).
            if (reps > 1 && !tools.empty() && (int)tools.size() < n) {
                const int period = static_cast<int>(tools.size());
                std::vector<int> tiled;
                tiled.reserve(n);
                for (int i = 0; i < n; ++i) tiled.push_back(tools[i % period]);
                tools.swap(tiled);
                NEOTKO_LOG(COLORMIX, "GRADIENT_REPEAT layer=" << layer_idx
                    << " role=" << (gv_is_top_role ? "Top" : "Penu")
                    << " reps=" << reps << " period=" << period
                    << " total=" << tools.size());
            }

            // NEOTKO_COLORMIX_TAG — s60: invert applies AFTER dither/band gen.
            // We flip the order of the entire per-line sequence so that the
            // gradient runs in the opposite direction without the user having
            // to swap tool slots or pct values manually. Equivalent visual
            // result, single-checkbox UX.
            // NEOTKO_COLORMIX_TAG — s61 BUG FIX: was reading the TOP-only key
            // (`interlayer_colormix_invert`) regardless of role, so a
            // Penultimate surface with invert toggled in the Penu dialog was
            // ignored (and vice versa: a Top invert leaked into Penu). Now
            // uses `gv.invert` which was loaded from the role-correct key in
            // the per-role view struct at the top of the loop.
            if (gv.invert && tools.size() > 1) {
                std::reverse(tools.begin(), tools.end());
                if (NeoDebug::enabled(NeoDebug::COLORMIX)) {
                    NEOTKO_LOG(COLORMIX, "INVERT_GRADIENT layer=" << layer_idx
                        << " role=" << (gv_is_top_role ? "Top" : "Penu")
                        << " n=" << tools.size() << " (reversed sequence)");
                }
            }
        }

        if (NeoDebug::enabled(NeoDebug::COLORMIX)) {
            std::ostringstream _s;
            _s << "SPLIT layer=" << layer_idx
               << " mode=" << (n_paths > 1 ? "monotonic" : "rectilinear")
               << " role=" << ExtrusionEntity::role_to_string(first_path->role())
               << " total_lines=" << raw_lines.size()
               << " tools=[";
            for (size_t i = 0; i < tools.size(); ++i) _s << (i?",":"") << "T" << tools[i];
            _s << "] surface=" << int(surface);
            NeoDebug::write(NeoDebug::COLORMIX, _s.str());
        }

        // NEOTKO_COLORMIX_TAG_START - unique-tool block merge
        // Distribute lines according to surface_color_mix_lane_mode (s58):
        //   0 = Default     — slot = path_idx % n_slots         (legacy)
        //   1 = GeoSort     — sort by ⊥ projection              (Opt A)
        //   2 = LaneQuant   — quantized lane per midpoint       (Opt B)
        //   3 = DirCluster  — cluster by direction + LaneQuant  (Opt C)
        // Then group by UNIQUE tool_id; unique_tool_order = first-occurrence order
        // so the first tool in the pattern prints first.
        const int n_slots = static_cast<int>(tools.size());
        const int lane_mode = config.surface_color_mix_lane_mode.value;
        std::string lane_summary;
        std::vector<int> slot_per_line =
            compute_slot_per_line(raw_lines, n_slots, lane_mode,
                                  NeoDebug::enabled(NeoDebug::COLORMIX) ? &lane_summary : nullptr);

        if (NeoDebug::enabled(NeoDebug::COLORMIX)) {
            NEOTKO_LOG(COLORMIX, "LANE_MODE mode=" << lane_mode
                << " (" << lane_summary << ") layer=" << layer_idx
                << " lines=" << raw_lines.size() << " slots=" << n_slots);
        }

        std::vector<int> unique_tool_order;
        std::map<int, std::vector<ExtrusionPath*>> tool_blocks;

        for (int path_idx = 0; path_idx < (int)raw_lines.size(); ++path_idx) {
            int slot     = slot_per_line[path_idx];
            int tool_idx = tools[slot];

            if (tool_blocks.find(tool_idx) == tool_blocks.end())
                unique_tool_order.push_back(tool_idx);

            auto& rl = raw_lines[path_idx];
            ExtrusionPath* new_path = new ExtrusionPath(rl.role, rl.mm3, rl.width, rl.height);
            new_path->polyline = std::move(rl.pl);
            encode_tool_in_path(new_path, tool_idx);
            tool_blocks[tool_idx].push_back(new_path);
        }

        if (tool_blocks.empty()) continue;

        // NEOTKO_COLORMIX_TAG — per-layer lead-tool rotation. OrcaSlicer batches
        // each tool's extrusions into a single contiguous T<n> block per layer
        // (the by_extruder routing cannot interleave tools within one layer), so
        // the only way to make consecutive top-surface layers visibly alternate
        // — and to land a tool change *inside* each layer's surface block — is to
        // rotate which tool leads each layer. Rotating unique_tool_order by the
        // layer index makes layer L start with tool[L % n], layer L+1 with the
        // next, etc. This guarantees a tool transition across every layer
        // boundary (and within multi-tool layers) without changing the per-tool
        // line content, so the surface blend reads as a true multi-tool gradient.
        if (unique_tool_order.size() > 1) {
            const size_t rot = static_cast<size_t>(layer_idx) % unique_tool_order.size();
            std::rotate(unique_tool_order.begin(),
                        unique_tool_order.begin() + rot,
                        unique_tool_order.end());
        }

        // Nearest-neighbor travel optimization within each tool's block.
        // Minimizes travel moves and allows endpoint flipping per line.
        for (int t : unique_tool_order)
            optimize_tool_block_travel(tool_blocks[t]);

        // Replace sub-collection with unique-tool blocks in first-occurrence order.
        // no_sort=true prevents path reordering and breaking block grouping.
        for (auto* e : sub->entities) delete e;
        sub->entities.clear();
        sub->no_sort = true;
        for (int t : unique_tool_order)
            for (auto* p : tool_blocks[t])
                sub->entities.push_back(p);

        debug_log(layer_idx, unique_tool_order, tool_blocks); // NeoDebug guard is inside debug_log()

        any_modified = true;
        // NEOTKO_COLORMIX_TAG_END - unique-tool block merge
    }

    int flags = 0;
    if (any_modified)    flags |= COLORMIX_FLAG_MODIFIED;
    if (any_unsplittable) flags |= COLORMIX_FLAG_UNSPLITTABLE;
    return flags;
}

// ---------------------------------------------------------------------------
// NEOTKO_COLORMIX_TAG — s60 numeric gradient (Step 1 of UX plan).
// Bresenham-style dither for "Linear 2-color" mode.
//
// Mathematical core: we want exactly `count_b = round(n_lines * pct_b/100)`
// instances of tool B distributed amongst `n_lines - count_b` instances of
// tool A, with the local frequency of B at position i approximating
// `pct_b/100`.  Bresenham's line algorithm achieves this with a single
// integer accumulator — no random sampling, no quality knobs, perfectly
// deterministic, optimal distribution.
//
// Compared to a hard band split ("AAA…BBB…") this gives the eye a smooth
// transition: at any sub-window of length W, the fraction of B is within
// 1/W of the target ratio.  Visually reads as a continuous gradient.
//
// Edge cases:
//   pct_a = 0   → all tool_b
//   pct_a = 100 → all tool_a
//   n_lines <= 0 → empty vector
// ---------------------------------------------------------------------------
// Apply easing curve to a position t ∈ [0,1]. The returned value is also in
// [0,1] and acts as the "effective t" that the dither uses to decide which
// tool wins. Linear (default) is the identity; other curves bias the
// transition zone toward one end of the gradient.
double SurfaceColorMix::colormix_easing_apply(double t, int easing, double gamma)
{
    t = std::clamp(t, 0.0, 1.0);
    switch (easing) {
    case kColormixEasing_EaseIn:    return t * t;
    case kColormixEasing_EaseOut:   return 1.0 - (1.0 - t) * (1.0 - t);
    case kColormixEasing_EaseInOut: return t * t * (3.0 - 2.0 * t); // smoothstep
    case kColormixEasing_Gamma:     {
        const double g = std::clamp(gamma, 0.1, 10.0);
        return std::pow(t, g);
    }
    case kColormixEasing_HardBand:
        // Step at t=0.5 — no transition zone, two clean halves.
        return (t < 0.5) ? 0.0 : 1.0;
    case kColormixEasing_Linear:
    default:                        return t;
    }
}

// Bresenham 2-color dither with easing.
//
// Algorithm: target_b_count(i) = (i+1) * pct_b / 100 in the LINEAR case.
// With easing, we replace the linear ramp by `easing(t) * pct_b * n / 100`,
// where t = i / (n-1). This way the cumulative count of B at position i is
// shaped by the easing curve — Bresenham still picks A or B based on whether
// the running count is ahead of or behind the target, giving optimally
// distributed emission for any monotonic ramp.
std::vector<int> SurfaceColorMix::build_dithered_tools_2color(
    int n_lines, int tool_a, int tool_b, int pct_a, int easing, double gamma)
{
    std::vector<int> out;
    if (n_lines <= 0) return out;
    out.reserve(static_cast<size_t>(n_lines));

    const int p_a = std::clamp(pct_a, 0, 100);
    const int p_b = 100 - p_a;
    if (p_b == 0) { out.assign(static_cast<size_t>(n_lines), tool_a); return out; }
    if (p_a == 0) { out.assign(static_cast<size_t>(n_lines), tool_b); return out; }

    // Total B emissions we want across the whole sequence.
    const double total_b_d = static_cast<double>(n_lines) * static_cast<double>(p_b) / 100.0;
    const int    total_b   = static_cast<int>(std::lround(total_b_d));

    // Walk the sequence, comparing emitted_b vs target_b(i). Easing reshapes
    // the target curve so emissions cluster where the easing function rises
    // fastest. Standard Bresenham fast-path when easing==Linear.
    int emitted_b = 0;
    const double denom = std::max(1.0, static_cast<double>(n_lines - 1));
    for (int i = 0; i < n_lines; ++i) {
        const double t_lin = (n_lines == 1) ? 0.5 : (static_cast<double>(i) / denom);
        const double t_eff = colormix_easing_apply(t_lin, easing, gamma);
        // target_b: how many B emissions we should have by position i (inclusive),
        // scaled so that target_b(n-1) == total_b. Bias by half so the first
        // and last picks aren't both A on symmetric ratios.
        const double target_b = t_eff * static_cast<double>(total_b)
                              + (t_eff - 0.5) * 0.0; // (centring already handled by ceil/lround)
        const int    need_b   = static_cast<int>(std::lround(target_b));
        if (emitted_b < need_b && emitted_b < total_b) {
            out.push_back(tool_b);
            ++emitted_b;
        } else {
            out.push_back(tool_a);
        }
    }
    return out;
}

// 3-color dither: morphs A → B → C across the sequence.
// Internally we run two independent Bresenham trackers (one for B, one for C)
// whose target curves are shaped so that:
//   - Tool A dominates at t=0
//   - Tool B peaks around the middle
//   - Tool C dominates at t=1
// The simplest reproducible way: split the sequence in two halves along the
// "A→B transition" and "B→C transition" markers using cumulative pct mass.
// At each step we pick whichever of {A, B, C} is most behind its expected
// share — a 3-way Bresenham. Optimal distribution; deterministic.
std::vector<int> SurfaceColorMix::build_dithered_tools_3color(
    int n_lines, int tool_a, int tool_b, int tool_c,
    int pct_a, int pct_b, int easing, double gamma, double overlap)
{
    std::vector<int> out;
    if (n_lines <= 0) return out;
    out.reserve(static_cast<size_t>(n_lines));

    int p_a = std::clamp(pct_a, 0, 100);
    int p_b = std::clamp(pct_b, 0, 100 - p_a);
    int p_c = 100 - p_a - p_b;

    // Target totals across the whole sequence.
    const double n = static_cast<double>(n_lines);
    const int target_a_total = static_cast<int>(std::lround(n * p_a / 100.0));
    const int target_b_total = static_cast<int>(std::lround(n * p_b / 100.0));
    const int target_c_total = n_lines - target_a_total - target_b_total;

    // Weight halfwidth controls how much each colour bleeds into its
    // neighbour's zone.
    //   ov=0.0  → halfwidth=0.5 → triangular weights → hard 3-band split
    //   ov=1.0  → halfwidth=1.0 → strong overlap, every colour appears in
    //                              every position (with locally varying odds)
    // Anchors: A @ t=0, B @ t=0.5, C @ t=1. We use a hat function for each:
    //   w_x(t) = max(0, halfwidth - |t - anchor_x|) / halfwidth
    // This is a generalised triangle whose support is [anchor - halfwidth,
    // anchor + halfwidth] clipped to [0,1]. The Bresenham deficit logic
    // below still drives the cumulative counts toward (p_a, p_b, p_c) so the
    // GLOBAL ratios are preserved exactly — only the LOCAL distribution
    // changes shape with overlap.
    const double halfwidth = 0.5 + std::clamp(overlap, 0.0, 1.0) * 0.5;

    // Pre-compute cumulative weight sums per tool across the whole sequence.
    // The expected emissions of tool x by position i is then
    //   expected_x(i) = cum_x[i] / area_x * target_x_total
    // which (a) starts at 0, (b) reaches target_x_total at i = n-1, (c) grows
    // monotonically and proportionally to where the tool's weight is non-zero.
    // This eliminates the "extra A band at the end" glitch that the previous
    // (cum_pos-based) target curves produced once a tool exhausted its quota.
    std::vector<double> cum_a(n_lines), cum_b(n_lines), cum_c(n_lines);
    double sum_a = 0.0, sum_b = 0.0, sum_c = 0.0;
    const double denom = std::max(1.0, static_cast<double>(n_lines - 1));
    for (int i = 0; i < n_lines; ++i) {
        const double t_lin = (n_lines == 1) ? 0.5 : (static_cast<double>(i) / denom);
        const double t_eff = colormix_easing_apply(t_lin, easing, gamma);
        auto hat = [&](double anchor) -> double {
            return std::max(0.0, halfwidth - std::abs(t_eff - anchor)) / halfwidth;
        };
        sum_a += hat(0.0);
        sum_b += hat(0.5);
        sum_c += hat(1.0);
        cum_a[i] = sum_a;
        cum_b[i] = sum_b;
        cum_c[i] = sum_c;
    }
    const double area_a = std::max(1e-9, sum_a);
    const double area_b = std::max(1e-9, sum_b);
    const double area_c = std::max(1e-9, sum_c);

    int emitted_a = 0, emitted_b = 0, emitted_c = 0;
    for (int i = 0; i < n_lines; ++i) {
        const double exp_a = (cum_a[i] / area_a) * static_cast<double>(target_a_total);
        const double exp_b = (cum_b[i] / area_b) * static_cast<double>(target_b_total);
        const double exp_c = (cum_c[i] / area_c) * static_cast<double>(target_c_total);

        // Tool with the largest deficit wins, sinking exhausted tools so the
        // tail-fill bias (A reappearing near t=1) cannot happen.
        const double def_a = (emitted_a < target_a_total) ? (exp_a - emitted_a) : -1e9;
        const double def_b = (emitted_b < target_b_total) ? (exp_b - emitted_b) : -1e9;
        const double def_c = (emitted_c < target_c_total) ? (exp_c - emitted_c) : -1e9;

        if (def_a >= def_b && def_a >= def_c)      { out.push_back(tool_a); ++emitted_a; }
        else if (def_b >= def_c)                   { out.push_back(tool_b); ++emitted_b; }
        else                                       { out.push_back(tool_c); ++emitted_c; }
    }
    return out;
}

// Custom hard bands. Cycles through up to 4 (tool, count) pairs (zero counts
// are skipped) until n_lines is reached. Useful when the user wants explicit
// banded gradients ("first 30 lines A, then 15 B, then 30 A again, repeat").
std::vector<int> SurfaceColorMix::build_custom_bands(
    int n_lines,
    int tool_a, int cnt_a,
    int tool_b, int cnt_b,
    int tool_c, int cnt_c,
    int tool_d, int cnt_d)
{
    std::vector<int> out;
    if (n_lines <= 0) return out;
    out.reserve(static_cast<size_t>(n_lines));

    struct Band { int tool; int count; };
    std::vector<Band> bands;
    // NEOTKO_COLORMIX_TAG — s60: skip slots with tool index < 0 ("off") in
    // addition to count == 0. Prevents the silent T0-fallback that happened
    // when the legacy config left tool_c/_d at their -1 default but the user
    // configured band counts for those slots.
    if (cnt_a > 0 && tool_a >= 0) bands.push_back({tool_a, cnt_a});
    if (cnt_b > 0 && tool_b >= 0) bands.push_back({tool_b, cnt_b});
    if (cnt_c > 0 && tool_c >= 0) bands.push_back({tool_c, cnt_c});
    if (cnt_d > 0 && tool_d >= 0) bands.push_back({tool_d, cnt_d});

    if (bands.empty()) {
        const int t = (tool_a >= 0) ? tool_a : 0;
        out.assign(static_cast<size_t>(n_lines), t);
        return out;
    }

    int produced = 0;
    while (produced < n_lines) {
        for (const Band& b : bands) {
            for (int j = 0; j < b.count && produced < n_lines; ++j, ++produced)
                out.push_back(b.tool);
            if (produced >= n_lines) break;
        }
    }
    return out;
}

// Geometric estimate of line count for a surface.
//   line_spacing = line_width * (1 - overlap)
//   For rectilinear at "best case" angle the line count ~ √area / spacing.
//   For irregular shapes we apply a pattern_factor and a √2 correction so
//   the estimate matches typical slicer output within ±15%.
int SurfaceColorMix::estimate_surface_line_count(
    double area_mm2,
    double line_width_mm,
    double overlap_fraction,
    double pattern_factor)
{
    if (area_mm2 <= 0.0 || line_width_mm <= 0.0) return 0;
    const double overlap = std::clamp(overlap_fraction, 0.0, 0.99);
    const double spacing = line_width_mm * (1.0 - overlap);
    if (spacing <= 1e-6) return 0;
    // sqrt(area) / spacing × √2 ≈ diagonal traversal of a square of area=area_mm2.
    const double side = std::sqrt(std::max(0.0, area_mm2));
    const double n = side * std::sqrt(2.0) / spacing * std::clamp(pattern_factor, 0.5, 1.5);
    if (n < 0.0) return 0;
    if (n > 1e6) return 1000000; // sanity cap
    return static_cast<int>(std::lround(n));
}

// ---------------------------------------------------------------------------
// Encode tool index in mm3_per_mm:  original + (tool_idx + 1) * 10.0
// GCode.cpp detects via mm3_per_mm >= 10.0, decodes: tool = floor/10 - 1
// ---------------------------------------------------------------------------
void SurfaceColorMix::encode_tool_in_path(ExtrusionPath* path, int tool_idx)
{
    // tool_idx is always a 0-based physical extruder index at this point.
    // Virtual MixedFilament digits are expanded to physical components before encoding
    // (in build_tool_list_from_pattern) so GCode.cpp decode needs no virtual resolution.
    // Clamp to 14 to support up to 15 physical extruders without wrapping.
    int safe_tool = std::max(0, std::min(tool_idx, 14));
    path->mm3_per_mm += static_cast<double>(safe_tool + 1) * 10.0;
}

// ---------------------------------------------------------------------------
// Debug logging
// ---------------------------------------------------------------------------
void SurfaceColorMix::debug_log(
    int layer_idx,
    const std::vector<int>& tools,
    const std::map<int, std::vector<ExtrusionPath*>>& grouped
) {
    if (!NeoDebug::enabled(NeoDebug::COLORMIX)) return;
    std::ostringstream _s;
    _s << "=== COLORMIX Layer " << layer_idx << " ===\n  Tools: [";
    for (size_t i = 0; i < tools.size(); ++i) _s << (i?",":"") << "T" << tools[i];
    _s << "]";
    for (const auto& pair : grouped) {
        double total_mm = 0.0;
        for (const auto* p : pair.second)
            total_mm += static_cast<double>(p->polyline.length()) / 1e6;
        _s << "\n  T" << pair.first << ": " << pair.second.size()
           << " paths, " << total_mm << " mm";
    }
    NeoDebug::write(NeoDebug::COLORMIX, _s.str());
}

// NEOTKO_COLORMIX_TAG_END

// NEOTKO_COLORMIX_TAG_START - MixedFilament UI helpers

// ---------------------------------------------------------------------------
// Translate a MixedFilament to a pattern string usable by ColorMix.
// Priority: manual_pattern > gradient_component_ids > ratio/component build.
// ---------------------------------------------------------------------------
std::string SurfaceColorMix::mixed_filament_to_pattern(const MixedFilament& mf)
{
    if (!mf.manual_pattern.empty())
        return mf.manual_pattern;
    if (!mf.gradient_component_ids.empty())
        return mf.gradient_component_ids;
    std::string pat;
    for (int i = 0; i < std::max(1, mf.ratio_a); i++)
        pat += std::to_string(mf.component_a);
    for (int i = 0; i < std::max(1, mf.ratio_b); i++)
        pat += std::to_string(mf.component_b);
    return pat;
}

// ---------------------------------------------------------------------------
// Parse mixed_filament_definitions string and build the ColorMixOption list.
// Enabled + non-deleted mixed entries come first, then physical filaments.
// ---------------------------------------------------------------------------
std::vector<ColorMixOption> SurfaceColorMix::get_mix_options(
    const std::string&              mixed_defs,
    const std::vector<std::string>& filament_colours)
{
    std::vector<ColorMixOption> result;

    const int num_physical = (int)filament_colours.size();

    if (!mixed_defs.empty()) {
        MixedFilamentManager mgr;
        // auto_generate must run before load_custom_entries so that auto rows
        // (custom=false) in the serialised data find their match in auto_rows_by_pair.
        // Without it every row is skipped ("auto row missing after regenerate").
        const bool was_auto = MixedFilamentManager::auto_generate_enabled();
        MixedFilamentManager::set_auto_generate_enabled(true);
        mgr.auto_generate(filament_colours);
        MixedFilamentManager::set_auto_generate_enabled(was_auto);
        mgr.load_custom_entries(mixed_defs, filament_colours);
        // Mirror PrintApply.cpp: compute ratio_a/ratio_b from mix_b_percent so that
        // mixed_filament_to_pattern() and extract_recipe_tools() dither correctly.
        // Mode 0 (LayerCycle/Simple) is the correct default — bounds unused in this mode.
        mgr.apply_gradient_settings(0, 0.0f, 1.0f, false);

        auto get_color = [&](unsigned int id) -> std::string {
            if (id >= 1 && id <= filament_colours.size())
                return filament_colours[id - 1];
            return "#888888";
        };

        int virtual_counter = 0;
        for (const auto& mf : mgr.mixed_filaments()) {
            if (mf.deleted || !mf.enabled) continue;

            ColorMixOption opt;
            opt.is_physical = false;
            // filament_id: 1-based, virtual slots start at num_physical+1.
            // Matches the digit encoding in build_tool_list_from_pattern():
            //   digit '5' (for 4-physical setup) → tool_idx 4 → virtual ID 5.
            opt.filament_id = num_physical + virtual_counter + 1;
            opt.pattern      = mixed_filament_to_pattern(mf);
            {
                const int pct_b = std::max(0, std::min(100, mf.mix_b_percent));
                const int pct_a = 100 - pct_b;
                opt.label = "Mixed " + std::to_string(virtual_counter + 1)
                          + ": F" + std::to_string(mf.component_a)
                          + "+F" + std::to_string(mf.component_b)
                          + " (" + std::to_string(pct_a) + "%/"
                          + std::to_string(pct_b) + "%)";
            }
            opt.tool_weights = SurfaceColorMix::extract_recipe_weights(mf, (size_t)num_physical);

            if (!mf.display_color.empty()) {
                opt.display_color = mf.display_color;
            } else {
                // Use mix_b_percent directly — ratio_a/ratio_b may be stale (not serialized).
                const int ra = std::max(0, 100 - mf.mix_b_percent);
                const int rb = mf.mix_b_percent;
                opt.display_color = MixedFilamentManager::blend_color(
                    get_color(mf.component_a),
                    get_color(mf.component_b),
                    ra, rb);
            }
            result.push_back(std::move(opt));
            ++virtual_counter;
        }
    }

    for (int i = 0; i < num_physical; i++) {
        ColorMixOption opt;
        opt.is_physical   = true;
        opt.filament_id   = i + 1;   // 1-based physical ID
        opt.label         = "F" + std::to_string(i + 1);
        opt.pattern       = std::to_string(i + 1);
        opt.display_color = filament_colours[i];
        result.push_back(std::move(opt));
    }

    return result;
}

// ---------------------------------------------------------------------------
// Returns the normalized blend weight per physical tool for a MixedFilament recipe.
// Calls extract_recipe_tools() to get the dithered full sequence, then counts
// tool frequencies → proportions.  0-based tool index → weight [0..1].
// Used by MultiPass "Normalize to MixedColor %" (Tab.cpp) to set layer_ratio[].
// ---------------------------------------------------------------------------
std::map<int,float> SurfaceColorMix::extract_recipe_weights(
    const MixedFilament& mf, size_t num_physical)
{
    const auto seq = extract_recipe_tools(mf, num_physical);
    if (seq.empty()) return {};

    std::map<int,int> counts;
    for (int t : seq) counts[t]++;

    const float total = static_cast<float>(seq.size());
    std::map<int,float> weights;
    for (auto& kv : counts)
        weights[kv.first] = static_cast<float>(kv.second) / total;
    return weights;
}
// NEOTKO_COLORMIX_TAG_END

// =============================================================================
// NEOTKO_MULTIPASS_TAG / NEOTKO_PATHBLEND_TAG / NEOTKO_NEOWEAVING_TAG stubs
// These sections reference PrintRegionConfig keys (multipass_*, pathblend_*,
// neoweave_*) that are NEOTKO_MULTIPASS/PATHBLEND/NEOWEAVING TAG keys absent
// from our base. Stubbed for Task 3 (engine files land, not yet wired).
// ColorMix preset path (Task 4) does NOT call these functions.
// =============================================================================

// --- MultiPassConfig::from_region_config stub ---
MultiPassConfig MultiPassConfig::from_region_config(const PrintRegionConfig& /*cfg*/, ExtrusionRole /*role*/)
{
    return MultiPassConfig{}; // always disabled
}

// --- SurfaceColorMix::multipass_from_profile_payload stub ---
MultiPassConfig SurfaceColorMix::multipass_from_profile_payload(
    const SurfaceEffectPayload& /*payload*/, ExtrusionRole /*role*/)
{
    return MultiPassConfig{};
}

// --- SurfacePassStack stubs ---
bool SurfacePassStack::all_solid() const { return true; }
std::string SurfacePassStack::to_json() const { return {}; }
SurfacePassStack SurfacePassStack::from_json(const std::string& /*text*/) { return {}; }
SurfacePassStack SurfacePassStack::synthesize_from_legacy(const PrintRegionConfig& /*cfg*/, ExtrusionRole /*role*/) { return {}; }
SurfacePassStack SurfacePassStack::resolve(const PrintRegionConfig& /*rc*/, ExtrusionRole /*role*/) { return {}; }
SurfacePassStack SurfacePassStack::resolve_for_zone(const DynamicPrintConfig& /*cfg*/, bool /*penu*/) { return {}; }
MultiPassConfig  SurfacePassStack::to_multipass_config(ExtrusionRole /*role*/) const { return MultiPassConfig{}; }
SurfacePassStack SurfacePassStack::from_multipass_config(const MultiPassConfig& /*mp*/) { return {}; }

// --- PathBlendPassConfig stubs ---
void PathBlendPassConfig::sync_legacy_view() {}

std::string PathBlendPassConfig::to_blob_json() const { return {}; }

PathBlendPassConfig PathBlendPassConfig::from_blob_json(const std::string& /*blob*/)
{
    return PathBlendPassConfig{};
}
PathBlendPassConfig PathBlendPassConfig::from_region_config(const PrintRegionConfig& /*cfg*/,
                                                            ExtrusionRole /*role*/)
{
    return PathBlendPassConfig{};
}

// --- PathBlendEngine stubs ---
bool PathBlendEngine::needs_blend(const ExtrusionPath& /*path*/, const PrintRegionConfig& /*cfg*/)
{
    return false;
}
// Overload 1: cfg-version
std::string PathBlendEngine::apply_path(
    const ExtrusionPath&,
    const PrintRegionConfig&,
    ExtrusionRole,
    GCodeWriter&,
    double, double, double, double, int, double,
    const std::function<Vec2d(const Point&)>&,
    std::map<int, double>*)
{
    return {};
}
// Overload 2: pb-version
std::string PathBlendEngine::apply_path(
    const ExtrusionPath&,
    const PathBlendPassConfig&,
    ExtrusionRole,
    GCodeWriter&,
    double, double, double, double, int, double,
    const std::function<Vec2d(const Point&)>&,
    std::map<int, double>*)
{
    return {};
}


// --- PathBlend runtime singletons (s88) ----------------------------------
// One instance per process. GUI writes, backend reads. The defaults match
// the s88 hardcoded behavior — leaving them untouched yields the post-s88
// canonical model verified by the user.
PathBlendSchedulerRuntime& PathBlendSchedulerRuntime::mut() {
    static PathBlendSchedulerRuntime g;
    return g;
}
const PathBlendSchedulerRuntime& PathBlendSchedulerRuntime::get() { return mut(); }

PathBlendDispatcherRuntime& PathBlendDispatcherRuntime::mut() {
    static PathBlendDispatcherRuntime g;
    return g;
}
const PathBlendDispatcherRuntime& PathBlendDispatcherRuntime::get() { return mut(); }

} // namespace Slic3r
