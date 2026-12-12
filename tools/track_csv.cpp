// velotrack_track_csv: run the C++ tracker offline on one sequence.
//
// Input (text, one record per line, '#' lines ignored):
//   F,<frame_idx>,<timestamp_us>                       starts a frame (also for empty frames)
//   D,<x>,<y>,<z>,<l>,<w>,<h>,<yaw>,<score>,<class_id>  a detection in the current frame
// Output (CSV with header): one row per reported track per frame:
//   frame_idx,track_id,x,y,z,l,w,h,yaw,vx,vy,vz,score,class_id
//
// Coordinates are whatever frame the caller uses (the nuScenes runner uses the GLOBAL
// frame, so ego motion is already removed and static objects have zero velocity).
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "velotrack/tracker.hpp"

using velotrack::BBox3D;

namespace {
struct Frame {
  long long idx = 0;
  long long t_us = 0;
  std::vector<BBox3D> dets;
};

std::vector<double> splitNumbers(const std::string& line) {
  std::vector<double> v;
  std::stringstream ss(line.substr(2));
  std::string tok;
  while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
  return v;
}

bool readFrames(std::istream& in, std::vector<Frame>& frames, std::string& err) {
  std::string line;
  int lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    if (line.empty() || line[0] == '#') continue;
    try {
      const auto v = splitNumbers(line);
      if (line.rfind("F,", 0) == 0 && v.size() == 2) {
        frames.push_back({static_cast<long long>(v[0]), static_cast<long long>(v[1]), {}});
      } else if (line.rfind("D,", 0) == 0 && v.size() == 9 && !frames.empty()) {
        BBox3D b;
        b.x = v[0]; b.y = v[1]; b.z = v[2];
        b.length = v[3]; b.width = v[4]; b.height = v[5];
        b.yaw = v[6]; b.score = v[7]; b.class_id = static_cast<int>(v[8]);
        frames.back().dets.push_back(b);
      } else {
        err = "malformed record at line " + std::to_string(lineno);
        return false;
      }
    } catch (const std::exception&) {
      err = "unparsable number at line " + std::to_string(lineno);
      return false;
    }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0]
              << " <input.txt|-> <output.csv|-> [min_hits max_age giou_gate min_birth_score]\n";
    return 2;
  }
  velotrack::TrackerConfig cfg;
  if (argc >= 7) {
    cfg.min_hits = std::stoi(argv[3]);
    cfg.max_age = std::stoi(argv[4]);
    cfg.giou_gate = std::stod(argv[5]);
    cfg.min_birth_score = std::stod(argv[6]);
  }

  std::vector<Frame> frames;
  std::string err;
  const std::string in_path = argv[1], out_path = argv[2];
  bool ok;
  if (in_path == "-") {
    ok = readFrames(std::cin, frames, err);
  } else {
    std::ifstream f(in_path);
    if (!f) { std::cerr << "cannot open " << in_path << "\n"; return 1; }
    ok = readFrames(f, frames, err);
  }
  if (!ok) { std::cerr << "error: " << err << "\n"; return 1; }

  std::ofstream fout;
  if (out_path != "-") {
    fout.open(out_path);
    if (!fout) { std::cerr << "cannot write " << out_path << "\n"; return 1; }
  }
  std::ostream& out = (out_path == "-") ? std::cout : fout;
  out << "frame_idx,track_id,x,y,z,l,w,h,yaw,vx,vy,vz,score,class_id\n";

  velotrack::Tracker tracker(cfg);
  long long prev_t = -1;
  char buf[512];
  for (const auto& fr : frames) {
    const double dt = (prev_t < 0) ? 0.0 : (fr.t_us - prev_t) * 1e-6;
    prev_t = fr.t_us;
    for (const auto& o : tracker.update(fr.dets, dt)) {
      const auto& b = o.box;
      std::snprintf(buf, sizeof(buf), "%lld,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.4f,%.4f,%.4f,%.4f,%d\n",
                    fr.idx, o.id, b.x, b.y, b.z, b.length, b.width, b.height, b.yaw,
                    o.velocity.x(), o.velocity.y(), o.velocity.z(), b.score, b.class_id);
      out << buf;
    }
  }
  return 0;
}
