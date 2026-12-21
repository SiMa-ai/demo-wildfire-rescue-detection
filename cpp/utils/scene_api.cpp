#pragma once

// Labels, drawing, and the Insight message, shared by main.cpp and the unit tests.
#include "utils/danger_api.cpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace yolo26_fire_rescue {

constexpr const char* kMetadataType = "fire-rescue";
inline const cv::Scalar kGreen(20, 255, 57);
inline const cv::Scalar kRed(0, 0, 255);

// Keeps each track's most-voted class, so a person briefly read as an animal stays a person.
class LabelVotes {
public:
  int vote(int track_id, int class_id, double score) {
    auto& votes = votes_[track_id];
    votes[class_id] += score;
    int best = votes.begin()->first;
    for (const auto& [id, total] : votes) {
      if (total > votes[best])
        best = id;
    }
    return best;
  }

private:
  std::map<int, std::map<int, double>> votes_;
};

inline double box_iou(const Detection& a, const Detection& b) {
  return iou(box_of(a), box_of(b));
}

inline std::vector<Detection> merge_overlaps(std::vector<Detection> boxes, double iou_threshold) {
  std::stable_sort(boxes.begin(), boxes.end(),
                   [](const Detection& a, const Detection& b) { return a.score > b.score; });
  std::vector<Detection> kept;
  for (const auto& box : boxes) {
    if (std::all_of(kept.begin(), kept.end(),
                    [&](const Detection& other) { return box_iou(box, other) <= iou_threshold; })) {
      kept.push_back(box);
    }
  }
  return kept;
}

// Tracks all living beings as one class, then labels each track by its votes.
inline std::vector<TrackedDetection> track_beings(ObjectTracker& tracker, LabelVotes& votes,
                                                  const std::vector<Detection>& living,
                                                  int frame_index) {
  std::map<std::array<float, 4>, int> raw;
  std::vector<Detection> one_class;
  for (const auto& d : living) {
    raw[{d.x1, d.y1, d.x2, d.y2}] = d.class_id;
    one_class.push_back(d);
    one_class.back().class_id = 0;
  }
  auto tracks = tracker.update(one_class, frame_index);
  for (auto& t : tracks)
    t.class_id = votes.vote(t.track_id, raw.at({t.x1, t.y1, t.x2, t.y2}), t.score);
  return tracks;
}

// Draws a label for the box (x1, y1)-(x2, y2) above it, or inside its top, or below it: the first
// spot that stays in the frame and does not cover a label already in `placed`. Same rule as Python.
inline cv::Rect draw_tag(cv::Mat& frame, const std::string& text, int x1, int y1, int y2,
                         const cv::Scalar& color, std::vector<cv::Rect>& placed) {
  int base = 0;
  const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &base);
  const int h = size.height + base + 6;
  const int w = size.width + 8;
  std::vector<int> rows;
  for (const int top : {y1 - h, y1, y2})
    if (top >= 0 && top + h <= frame.rows) rows.push_back(top);
  if (rows.empty()) rows.push_back(std::max(0, y1));
  int top = rows.front();
  for (const int candidate : rows) {
    const cv::Rect r(x1, candidate, w, h);
    bool clear = true;
    for (const auto& p : placed)
      if ((r & p).area() > 0) { clear = false; break; }
    if (clear) { top = candidate; break; }
  }
  const cv::Rect rect(x1, top, w, h);
  cv::rectangle(frame, rect, color, cv::FILLED);
  cv::putText(frame, text, cv::Point(x1 + 4, top + size.height + 3), cv::FONT_HERSHEY_SIMPLEX, 0.6,
              cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
  placed.push_back(rect);
  return rect;
}

inline void draw_frame(cv::Mat& frame, const std::vector<Verdict>& beings) {
  for (const auto& being : beings) {
    const cv::Point a(static_cast<int>(being.box[0]), static_cast<int>(being.box[1]));
    const cv::Point b(static_cast<int>(being.box[2]), static_cast<int>(being.box[3]));
    cv::rectangle(frame, a, b, being.in_fire ? kRed : kGreen, 3, cv::LINE_AA);
  }
  std::vector<cv::Rect> placed;
  for (const auto& being : beings)
    draw_tag(frame, being.in_fire ? being.label + " IN FIRE" : being.label,
             static_cast<int>(being.box[0]), static_cast<int>(being.box[1]),
             static_cast<int>(being.box[3]), being.in_fire ? kRed : kGreen, placed);
}

// Per-frame results. The type is the app's own, so Insight shows the drawn video.
inline std::string frame_metadata(const std::vector<Verdict>& beings) {
  auto r = [](double v) { return std::nearbyint(v * 10.0) / 10.0; };
  nlohmann::ordered_json out;
  out["beings"] = nlohmann::ordered_json::array();
  int in_fire = 0;
  for (const auto& b : beings) {
    nlohmann::ordered_json being;
    being["id"] = b.track_id;
    being["label"] = b.label;
    being["in_fire"] = b.in_fire;
    being["bbox"] = {r(b.box[0]), r(b.box[1]), r(b.box[2] - b.box[0]), r(b.box[3] - b.box[1])};
    out["beings"].push_back(being);
    in_fire += b.in_fire;
  }
  out["in_fire"] = in_fire;
  return out.dump();
}

/// Reads the list at a nested key, such as {"models", "life", "classes"}, written either inline
/// ("classes: [person, dog]") or as a block with one "- item" per line.
inline std::vector<std::string> read_yaml_list(const std::filesystem::path& path,
                                               const std::vector<std::string>& keys) {
  auto clean = [](std::string item) {
    if (const auto hash = item.find(" #"); hash != std::string::npos)
      item.erase(hash);
    item.erase(0, item.find_first_not_of(" \t\"'"));
    const auto last = item.find_last_not_of(" \t\"'");
    item.erase(last == std::string::npos ? 0 : last + 1);
    return item;
  };
  std::ifstream input(path);
  std::vector<std::string> items;
  std::size_t depth = 0;
  std::vector<int> indents;
  int list_indent = -1;
  for (std::string line; std::getline(input, line);) {
    const auto first = line.find_first_not_of(' ');
    if (first == std::string::npos || line[first] == '#')
      continue;
    const int indent = static_cast<int>(first);
    std::string text = line.substr(first);
    if (list_indent >= 0) {
      if (text.rfind("- ", 0) == 0 && indent >= list_indent) {
        if (const auto item = clean(text.substr(2)); !item.empty())
          items.push_back(item);
        continue;
      }
      break;
    }
    while (!indents.empty() && indent <= indents.back()) {
      indents.pop_back();
      --depth;
    }
    const auto colon = text.find(':');
    if (colon == std::string::npos || depth >= keys.size() || text.substr(0, colon) != keys[depth])
      continue;
    indents.push_back(indent);
    if (++depth < keys.size())
      continue;
    std::string value = clean(text.substr(colon + 1));
    if (value.empty()) {
      list_indent = indent; // "- item" lines follow
      continue;
    }
    value.erase(std::remove(value.begin(), value.end(), '['), value.end());
    value.erase(std::remove(value.begin(), value.end(), ']'), value.end());
    for (std::size_t start = 0; start <= value.size();) {
      const auto end = std::min(value.find(',', start), value.size());
      if (const auto item = clean(value.substr(start, end - start)); !item.empty())
        items.push_back(item);
      start = end + 1;
    }
    break;
  }
  return items;
}

} // namespace yolo26_fire_rescue
