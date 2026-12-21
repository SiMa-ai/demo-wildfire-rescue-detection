#pragma once

// Decides, per frame, which people and animals are in or near fire. Frames are held back
// `lookahead` frames so each decision can use what happens next in the shot.
#include "utils/tracker_api.cpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace yolo26_fire_rescue {

constexpr int kScale = 4;
constexpr int kMinFlamePx = 6;
constexpr int kMinBlobPx = 6;
constexpr std::size_t kFireWindow = 12;
constexpr int kVoteFrames = 18;
constexpr int kMinShown = 3;
constexpr double kFullFrame = 0.9;
constexpr double kFullFrameScore = 0.7;
constexpr double kWide = 2.0;
constexpr double kWideScore = 0.4;
constexpr double kEdgePx = 8;
constexpr int kRelease = 12;
constexpr std::size_t kBackfill = 6;
constexpr double kGroupGap = 0.25;
constexpr double kRecentFireS = 3.0;
constexpr double kGlow = 0.01;
constexpr double kCutDistance = 0.35;
constexpr double kCutPixelDiff = 35;
constexpr double kCloseup = 0.45;
constexpr double kSceneFire = 0.003;
constexpr double kBurning = 0.004;

using Box = std::array<double, 4>; // x1, y1, x2, y2

struct Being {
  int track_id = 0;
  std::string label;
  Box box{};
};

struct Verdict {
  int track_id = 0;
  std::string label;
  Box box{};
  bool in_fire = false;
};

struct Decided {
  int index = 0;
  cv::Mat frame;
  int64_t pts_ns = 0;
  std::vector<Verdict> beings;
};

inline Box box_of(const Detection& d) {
  return {d.x1, d.y1, d.x2, d.y2};
}

inline double iou(const Box& a, const Box& b) {
  const double ix = std::max(0.0, std::min(a[2], b[2]) - std::max(a[0], b[0]));
  const double iy = std::max(0.0, std::min(a[3], b[3]) - std::max(a[1], b[1]));
  const double inter = ix * iy;
  const double uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return uni > 0 ? inter / uni : 0.0;
}

inline double box_gap(const Box& a, const Box& b) {
  const double dx = std::max(0.0, std::max(a[0], b[0]) - std::min(a[2], b[2]));
  const double dy = std::max(0.0, std::max(a[1], b[1]) - std::min(a[3], b[3]));
  return std::sqrt(dx * dx + dy * dy);
}

// Python floor division.
inline int floor_div(int a, int b) {
  return a / b - ((a % b != 0) && ((a < 0) != (b < 0)));
}

// Rejects low-score look-alikes: smoke filling the frame as an animal, a parachute as a wide
// person.
inline bool plausible(const Detection& box, const std::string& label, int width, int height) {
  const double w = static_cast<double>(box.x2) - box.x1, h = static_cast<double>(box.y2) - box.y1;
  const double score = box.score;
  if (label != "person" && score < kFullFrameScore && w >= kFullFrame * width &&
      h >= kFullFrame * height) {
    return false;
  }
  const bool cut = box.x1 <= kEdgePx || box.y1 <= kEdgePx || box.x2 >= width - kEdgePx ||
                   box.y2 >= height - kEdgePx;
  return !(w >= kWide * h && score < kWideScore && !cut);
}

inline cv::Mat red_minus_blue(const cv::Mat& bgr) {
  cv::Mat red, blue, out;
  cv::extractChannel(bgr, red, 2);
  cv::extractChannel(bgr, blue, 0);
  cv::subtract(red, blue, out);
  return out;
}

inline cv::Mat flame_mask(const cv::Mat& bgr) {
  static const cv::Mat dilate_kernel = cv::Mat::ones(5, 5, CV_8U);
  cv::Mat hsv, hot, reddish, orange, white, grown, core, out;
  cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
  cv::inRange(hsv, cv::Scalar(0, 90, 190), cv::Scalar(35, 255, 255), hot);
  cv::inRange(red_minus_blue(bgr), cv::Scalar(90), cv::Scalar(255), reddish);
  cv::bitwise_and(hot, reddish, orange);
  cv::inRange(hsv, cv::Scalar(0, 0, 245), cv::Scalar(180, 80, 255), white);
  cv::dilate(orange, grown, dilate_kernel);
  cv::bitwise_and(white, grown, core);
  cv::bitwise_or(orange, core, out);
  return out;
}

inline cv::Mat glow_mask(const cv::Mat& bgr) {
  cv::Mat hsv, warm, reddish, out;
  cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
  cv::inRange(hsv, cv::Scalar(8, 80, 150), cv::Scalar(30, 255, 255), warm);
  cv::inRange(red_minus_blue(bgr), cv::Scalar(60), cv::Scalar(255), reddish);
  cv::bitwise_and(warm, reddish, out);
  return out;
}

inline void blank_boxes(cv::Mat& mask, const std::vector<Detection>& boxes) {
  for (const auto& b : boxes) {
    cv::rectangle(mask,
                  cv::Point(floor_div(static_cast<int>(b.x1), kScale),
                            floor_div(static_cast<int>(b.y1), kScale)),
                  cv::Point(floor_div(static_cast<int>(b.x2), kScale),
                            floor_div(static_cast<int>(b.y2), kScale)),
                  cv::Scalar(0), cv::FILLED);
  }
}

class SceneCuts {
public:
  bool operator()(const cv::Mat& frame) {
    cv::Mat small, hsv, hist, gray_full, gray;
    cv::resize(frame, small, cv::Size(160, 90));
    cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);
    const int channels[] = {0, 1};
    const int sizes[] = {16, 8};
    const float h_range[] = {0, 180}, s_range[] = {0, 256};
    const float* ranges[] = {h_range, s_range};
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hist, 2, sizes, ranges);
    cv::normalize(hist, hist);
    cv::cvtColor(small, gray_full, cv::COLOR_BGR2GRAY);
    cv::resize(gray_full, gray, cv::Size(64, 36));
    const cv::Mat prev_hist = hist_, prev_gray = gray_;
    hist_ = hist;
    gray_ = gray;
    if (prev_hist.empty())
      return false;
    cv::Mat diff;
    cv::absdiff(prev_gray, gray, diff);
    return cv::compareHist(prev_hist, hist, cv::HISTCMP_BHATTACHARYYA) > kCutDistance ||
           cv::mean(diff)[0] > kCutPixelDiff;
  }

private:
  cv::Mat hist_, gray_;
};

// Python round(): half to even.
inline int round_even(double v) {
  return static_cast<int>(std::nearbyint(v));
}

class DangerJudge {
public:
  struct Flames {
    std::optional<cv::Mat> flames; // none until fire was confirmed in the recent window
    bool confirmed = false;
    std::optional<double> glow;
  };

  DangerJudge(double fps, int height, double near_distance, double lookahead_s)
      : height_(height), near_distance_(near_distance),
        recent_frames_(std::max(1, round_even(kRecentFireS * fps))),
        lookahead_(std::max(kVoteFrames, round_even(lookahead_s * fps))) {}

  int lookahead() const {
    return lookahead_;
  }

  void new_shot() {
    ++shot_;
    fire_seen_.clear();
  }

  // Flame pixels at 1/kScale size outside people, and whether a fire box really holds flames.
  Flames flames(const cv::Mat& frame, const std::vector<Detection>& living,
                const std::vector<Detection>& fire_boxes) {
    cv::Mat small;
    cv::resize(frame, small, cv::Size(frame.cols / kScale, frame.rows / kScale), 0, 0,
               cv::INTER_NEAREST);
    cv::Mat flames = flame_mask(small);
    blank_boxes(flames, living);
    Flames out;
    for (const auto& b : fire_boxes) {
      auto span = [](int lo, int hi, int dim) {
        return std::pair<int, int>{std::clamp(floor_div(lo, kScale), 0, dim),
                                   std::clamp(-floor_div(-hi, kScale), 0, dim)};
      };
      const auto [y1, y2] = span(static_cast<int>(b.y1), static_cast<int>(b.y2), flames.rows);
      const auto [x1, x2] = span(static_cast<int>(b.x1), static_cast<int>(b.x2), flames.cols);
      if (y2 <= y1 || x2 <= x1)
        continue;
      const int size = (y2 - y1) * (x2 - x1);
      if (cv::countNonZero(flames(cv::Range(y1, y2), cv::Range(x1, x2))) >=
          std::max(4.0, 0.02 * size)) {
        out.confirmed = true;
        break;
      }
    }
    fire_seen_.push_back(out.confirmed);
    if (fire_seen_.size() > kFireWindow)
      fire_seen_.pop_front();
    const cv::Mat glow = glow_mask(small);
    cv::Mat outside(glow.size(), CV_8UC1, cv::Scalar(255)), glow_outside;
    blank_boxes(outside, living);
    const int free = cv::countNonZero(outside);
    cv::bitwise_and(glow, outside, glow_outside);
    if (free > glow.total() * 0.03)
      out.glow = static_cast<double>(cv::countNonZero(glow_outside)) / free;
    if (std::none_of(fire_seen_.begin(), fire_seen_.end(), [](bool v) { return v; }))
      return out;
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(flames, labels, stats, centroids, 8);
    std::vector<uint8_t> tiny(static_cast<std::size_t>(count), 0);
    bool any_tiny = false;
    for (int i = 1; i < count; ++i) {
      tiny[i] = stats.at<int>(i, cv::CC_STAT_AREA) < kMinBlobPx;
      any_tiny |= tiny[i] != 0;
    }
    if (any_tiny) {
      for (int y = 0; y < flames.rows; ++y) {
        const int* label_row = labels.ptr<int>(y);
        uint8_t* row = flames.ptr<uint8_t>(y);
        for (int x = 0; x < flames.cols; ++x) {
          if (tiny[label_row[x]])
            row[x] = 0;
        }
      }
    }
    out.flames = flames;
    return out;
  }

  bool near_flames(const Box& box, const std::optional<cv::Mat>& flames) const {
    if (!flames)
      return false;
    const int h = flames->rows, w = flames->cols;
    const double margin = near_distance_ * (box[3] - box[1]);
    const int x1 = std::max(0, static_cast<int>((box[0] - margin) / kScale));
    const int x2 = std::min(w, static_cast<int>((box[2] + margin) / kScale) + 1);
    const int y1 = std::max(0, static_cast<int>((box[1] - margin) / kScale));
    const int y2 = std::min(h, static_cast<int>((box[3] + margin) / kScale) + 1);
    return y2 > y1 && x2 > x1 &&
           cv::countNonZero((*flames)(cv::Range(y1, y2), cv::Range(x1, x2))) >= kMinFlamePx;
  }

  // tracks: from the tracker; detections: every box, confirmed or not.
  std::vector<Decided> add(int index, const cv::Mat& frame, int64_t pts_ns,
                           const std::vector<Detection>& living,
                           const std::vector<Detection>& fire_boxes,
                           const std::vector<Being>& tracks, const std::vector<Box>& detections) {
    const Flames f = flames(frame, living, fire_boxes);
    const double scene_fire = f.flames ? static_cast<double>(cv::countNonZero(*f.flames)) /
                                             static_cast<double>(f.flames->total())
                                       : 0.0;
    info_[index] = {shot_, f.confirmed, scene_fire, f.glow};
    for (const auto& t : tracks) {
      const bool closeup = t.box[3] - t.box[1] >= kCloseup * height_;
      near_log_[{shot_, t.track_id}][index] = {near_flames(t.box, f.flames), closeup};
    }
    pending_.push_back({index, shot_, frame, pts_ns, tracks, detections, false});
    if (pending_.size() > kBackfill) {
      backfill(pending_[pending_.size() - kBackfill - 1], pending_.size() - kBackfill,
               pending_.size());
    }
    std::vector<Decided> out;
    while (pending_.size() > static_cast<std::size_t>(lookahead_)) {
      Entry entry = std::move(pending_.front());
      pending_.pop_front();
      out.push_back(decide(entry));
    }
    forget(index);
    return out;
  }

  std::vector<Decided> flush() {
    std::vector<Decided> out;
    while (!pending_.empty()) {
      Entry entry = std::move(pending_.front());
      pending_.pop_front();
      out.push_back(decide(entry));
    }
    return out;
  }

private:
  struct Info {
    int shot = 0;
    bool confirmed = false;
    double scene_fire = 0.0;
    std::optional<double> glow;
  };
  struct Entry {
    int index = 0;
    int shot = 0;
    cv::Mat frame;
    int64_t pts_ns = 0;
    std::vector<Being> beings;
    std::vector<Box> detections;
    bool backfilled = false;
  };
  using Key = std::pair<int, int>; // shot, track id

  // Draws a shot's first detections as the track they become a few frames later (pending_[lo, hi)).
  void backfill(Entry& entry, std::size_t lo, std::size_t hi) {
    entry.backfilled = true;
    std::vector<Box> known;
    for (const auto& b : entry.beings)
      known.push_back(b.box);
    for (const auto& box : entry.detections) {
      if (std::any_of(known.begin(), known.end(), [&](const Box& k) { return iou(box, k) > 0.5; }))
        continue;
      for (std::size_t i = lo; i < hi; ++i) {
        const Entry& other = pending_[i];
        if (other.shot != entry.shot)
          break;
        const auto match = std::find_if(other.beings.begin(), other.beings.end(),
                                        [&](const Being& t) { return iou(box, t.box) > 0.5; });
        if (match != other.beings.end()) {
          const Being found{match->track_id, match->label, box};
          entry.beings.push_back(found);
          ++backfilled_[{entry.shot, found.track_id}];
          known.push_back(box);
          break;
        }
      }
    }
  }

  bool fire_between(int lo, int hi, std::optional<int> shot) const {
    for (auto it = info_.lower_bound(lo); it != info_.end() && it->first <= hi; ++it) {
      if (it->second.confirmed && (!shot || it->second.shot == *shot))
        return true;
    }
    return false;
  }

  static bool vote(bool local, bool closeup, const Info& info, bool fire_now, bool recent_fire) {
    if (local || info.scene_fire >= kBurning)
      return true;
    if (!closeup)
      return false;
    return info.scene_fire >= kSceneFire || fire_now ||
           (recent_fire && (!info.glow || *info.glow >= kGlow));
  }

  template <typename Map> static int count_of(const Map& map, const Key& key) {
    const auto it = map.find(key);
    return it == map.end() ? 0 : static_cast<int>(it->second);
  }

  Decided decide(Entry& entry) {
    if (!entry.backfilled)
      backfill(entry, 0, std::min(kBackfill, pending_.size()));
    const int index = entry.index, shot = entry.shot;
    std::vector<Being> beings;
    for (const auto& b : entry.beings) {
      const auto log = near_log_.find({shot, b.track_id});
      const int shown = (log == near_log_.end() ? 0 : static_cast<int>(log->second.size())) +
                        count_of(backfilled_, {shot, b.track_id});
      if (shown >= kMinShown)
        beings.push_back(b);
    }
    const bool shot_fire = fire_between(index - 4 * recent_frames_, index + lookahead_, shot);
    // Close-ups cut in from a fire scene: only when their own shot shows no fire.
    const bool recent_fire =
        !shot_fire && fire_between(index - recent_frames_, index + kVoteFrames, std::nullopt);
    std::map<int, bool> fire_now;
    std::vector<bool> red;
    for (const auto& b : beings) {
      int yes = 0, total = 0;
      if (const auto log = near_log_.find({shot, b.track_id}); log != near_log_.end()) {
        for (const auto& [i, near] : log->second) {
          const auto [local, closeup] = near;
          if (std::abs(i - index) > kVoteFrames)
            continue;
          if (closeup && !fire_now.count(i))
            fire_now[i] = fire_between(i - kVoteFrames, i + kVoteFrames, shot);
          yes += vote(local, closeup, info_.at(i), closeup && fire_now[i], recent_fire);
          ++total;
        }
      }
      red.push_back(yes * 2 > total);
    }
    for (bool changed = true; changed;) {
      changed = false;
      for (std::size_t a = 0; a < beings.size(); ++a) {
        if (red[a])
          continue;
        for (std::size_t b = 0; b < beings.size(); ++b) {
          const Box &box_a = beings[a].box, &box_b = beings[b].box;
          const double gap = kGroupGap * std::min(box_a[3] - box_a[1], box_b[3] - box_b[1]);
          if (red[b] && box_gap(box_a, box_b) <= gap) {
            red[a] = changed = true;
            break;
          }
        }
      }
    }
    Decided decided{index, entry.frame, entry.pts_ns, {}};
    for (std::size_t n = 0; n < beings.size(); ++n) {
      const Key key{shot, beings[n].track_id};
      const auto held = held_.find(key);
      const auto [was_red, green_run] =
          held == held_.end() ? std::pair<bool, int>{false, 0} : held->second;
      bool is_red = red[n];
      if (is_red) {
        held_[key] = {true, 0};
      } else if (was_red && green_run + 1 < kRelease) {
        held_[key] = {true, green_run + 1};
        is_red = true;
      } else {
        held_[key] = {false, 0};
      }
      decided.beings.push_back({beings[n].track_id, beings[n].label, beings[n].box, is_red});
    }
    return decided;
  }

  void forget(int index) {
    const int oldest_shot = pending_.empty() ? shot_ : pending_.front().shot;
    const Key first_kept{oldest_shot, INT_MIN};
    near_log_.erase(near_log_.begin(), near_log_.lower_bound(first_kept));
    held_.erase(held_.begin(), held_.lower_bound(first_kept));
    backfilled_.erase(backfilled_.begin(), backfilled_.lower_bound(first_kept));
    info_.erase(info_.begin(), info_.lower_bound(index - lookahead_ - 5 * recent_frames_));
  }

  int height_;
  double near_distance_;
  int recent_frames_;
  int lookahead_;
  int shot_ = 0;
  std::deque<bool> fire_seen_;
  std::deque<Entry> pending_;
  std::map<int, Info> info_;
  std::map<Key, std::map<int, std::pair<bool, bool>>> near_log_;
  std::map<Key, int> backfilled_;
  std::map<Key, std::pair<bool, int>> held_;
};

} // namespace yolo26_fire_rescue
