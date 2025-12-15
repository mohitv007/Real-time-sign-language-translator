import cv2
import mediapipe as mp
import numpy as np
from collections import Counter
import time
import os
import csv
import sys

class SignLanguageTranslator:
    def __init__(self):
        # MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Translation & stability
        self.current_text = ""
        self.last_gesture = ""
        self.gesture_buffer = []
        self.gesture_count = 0
        self.gesture_threshold = 8   # frames required for stable registration
        self.buffer_size = 6


        # Dataset & kNN
        self.knn_csv = "landmarks_knn.csv"
        self.knn_data = []  # list of (feat (np.array), label)
        self.use_knn = True
        self.knn_threshold = 0.6   
        self.mirror_augment = True  
        self.load_dataset_knn()

        # UI / modes
        self.labeling_mode = False  
        self.hand_landmarks = None

   
    def _landmarks_to_feature(self, landmarks):
        """Normalize landmarks: wrist origin, scale by max distance -> flattened (42,)"""
        pts = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)
        wrist = pts[0].copy()
        pts = pts - wrist
        maxd = np.linalg.norm(pts, axis=1).max()
        if maxd == 0:
            maxd = 1.0
        pts = pts / maxd
        return pts.flatten()

    def save_landmarks_to_csv(self, landmarks, label, csv_path=None):
        """Append normalized feature + label to CSV. Also optionally save mirrored sample."""
        if csv_path is None:
            csv_path = self.knn_csv
        feat = self._landmarks_to_feature(landmarks)
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow([f"x{i}" for i in range(len(feat))] + ["label"])
            w.writerow(list(feat) + [label])
        # mirror augmentation (flip x coordinates)
        if self.mirror_augment:
            feat_m = feat.copy()
            feat_m[0::2] = -feat_m[0::2]  # negate x coordinates in flattened [x,y,x,y,...]
            with open(csv_path, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow(list(feat_m) + [label + "_m"])
        print(f"[SAVED] label='{label}' (mirror={self.mirror_augment}) -> {csv_path}")

    def load_dataset_knn(self, csv_path=None):
        """Load CSV into self.knn_data."""
        if csv_path is None:
            csv_path = self.knn_csv
        self.knn_data = []
        if not os.path.exists(csv_path):
            print(f"[kNN] no dataset file found at '{csv_path}'")
            return
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            rows = list(reader)
            if len(rows) <= 1:
                print("[kNN] dataset CSV empty")
                return
            for r in rows[1:]:
                feat = np.array([float(x) for x in r[:-1]], dtype=np.float32)
                label = r[-1]
                self.knn_data.append((feat, label))
        print(f"[kNN] loaded {len(self.knn_data)} samples from '{csv_path}'")

    def predict_knn(self, feat, k=3):
        """Return (label, avg_distance) or (None, avg_distance) if no dataset."""
        if not self.knn_data:
            return None, None
        dists = [(np.linalg.norm(feat - s[0]), s[1]) for s in self.knn_data]
        dists.sort(key=lambda x: x[0])
        topk = dists[:min(k, len(dists))]
        avgd = sum(d for d, _ in topk) / len(topk)
        labels = [lab for _, lab in topk]
        vote = Counter(labels).most_common(1)[0][0]
        return vote, avgd

    # ----- simple rule fallback (small set) -----
    def calculate_finger_states(self, landmarks):
        tips = [4, 8, 12, 16, 20]
        pips = [3, 6, 10, 14, 18]
        fingers_up = []
        # Thumb heuristic: compare tip vs ip x (works for many cases)
        fingers_up.append(1 if landmarks[4].x < landmarks[3].x else 0)
        for tip, pip in zip(tips[1:], pips[1:]):
            fingers_up.append(1 if landmarks[tip].y < landmarks[pip].y else 0)
        return fingers_up

    def recognize_rule(self, landmarks):
        f = self.calculate_finger_states(landmarks)
        # Only a few high-confidence rules (we'll rely on kNN for custom labels)
        if f == [0,1,1,1,1]:
            return "B"
        if f == [1,1,1,1,1]:
            return "FIVE"
        if f == [0,0,0,0,1] or f == [1,0,0,0,1]:
            return "I"
        if f == [0,1,1,0,0]:
            # V vs U by spacing
            dist = np.sqrt((landmarks[8].x - landmarks[12].x)**2 + (landmarks[8].y - landmarks[12].y)**2)
            return "V" if dist > 0.08 else "U"
        return "UNKNOWN"

    # ----- stability / registering recognized letters into text -----
    def update_translation(self, gesture):
        if gesture is None or gesture in ("UNKNOWN", "NONE"):
            return
        self.gesture_buffer.append(gesture)
        if len(self.gesture_buffer) > self.buffer_size:
            self.gesture_buffer.pop(0)
        if len(self.gesture_buffer) >= self.buffer_size:
            most_common = Counter(self.gesture_buffer).most_common(1)[0][0]
            if most_common == self.last_gesture:
                self.gesture_count += 1
            else:
                self.gesture_count = 1
                self.last_gesture = most_common
            if self.gesture_count >= self.gesture_threshold:
                if most_common == "SPACE":
                    self.current_text += " "
                elif most_common == "DELETE":
                    self.current_text = self.current_text[:-1]
                else:
                    self.current_text += most_common
                    print(f"[REGISTERED] {most_common}  | Current text: {self.current_text}")
                # reset
                self.gesture_count = 0
                self.gesture_buffer = []

    # ----- drawing UI -----
    def draw_info_panel(self, frame, gesture, fingers, knn_info=None):
        h, w = frame.shape[:2]
        # top bar
        cv2.rectangle(frame, (5,5), (w-5,110), (0,0,0), -1)
        cv2.putText(frame, f"Mode: {'LABELING' if self.labeling_mode else 'PREDICT'}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0) if self.labeling_mode else (0,200,200), 2)
        cv2.putText(frame, f"Detected: {gesture}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
        cv2.putText(frame, f"Text: {self.current_text}", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)

        # kNN info (distance)
        y = 130
        if knn_info is not None:
            label, avgd = knn_info
            cv2.putText(frame, f"kNN: {label} | avg_dist: {avgd:.4f} | thr: {self.knn_threshold:.3f}", (10,y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        else:
            cv2.putText(frame, f"kNN: no-samples", (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        # controls
        cv2.putText(frame, "Controls: g-toggle label mode | s-save (in label mode) | k-toggle kNN | c-clear | q-quit",
                    (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

        # show fingers array
        cv2.putText(frame, f"Fingers: {fingers}", (w-300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

        return frame

    # ----- main loop -----
    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            print("Error: could not open webcam")
            return

        print("Running. Controls: g-toggle label mode | s-save (in label mode) | k-toggle kNN | c-clear | q-quit")
        fps_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]

            results = self.hands.process(rgb)
            gesture = "NONE"
            fingers = [0,0,0,0,0]
            knn_info = None

            if results.multi_hand_landmarks:
                hand_landmark = results.multi_hand_landmarks[0]
                self.hand_landmarks = hand_landmark
                landmarks = hand_landmark.landmark

                # draw landmarks
                self.mp_draw.draw_landmarks(frame, hand_landmark, self.mp_hands.HAND_CONNECTIONS)

                # simple finger state for UI
                fingers = self.calculate_finger_states(landmarks)

                # build feature and try kNN if available and enabled
                feat = self._landmarks_to_feature(landmarks)
                label_pred, avgd = self.predict_knn(feat) if self.knn_data and self.use_knn else (None, None)
                if label_pred is not None and avgd is not None:
                    knn_info = (label_pred, avgd)
                    # accept if avgd < threshold
                    if avgd < self.knn_threshold:
                        gesture = label_pred
                    else:
                        gesture = self.recognize_rule(landmarks)
                else:
                    gesture = self.recognize_rule(landmarks)

                # update translation (register stable)
                self.update_translation(gesture)

            # draw ui & info
            frame = self.draw_info_panel(frame, gesture, fingers, knn_info)

            # show FPS
            fps = 1.0 / (time.time() - fps_time) if (time.time() - fps_time) > 0 else 0.0
            fps_time = time.time()
            cv2.putText(frame, f"FPS: {fps:.1f}", (w-120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.imshow("Sign Language Translator (label-mode: press 'g')", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('g'):
                # toggle labeling mode
                self.labeling_mode = not self.labeling_mode
                print(f"[MODE] Labeling mode {'ON' if self.labeling_mode else 'OFF'}")
            elif key == ord('k'):
                self.use_knn = not self.use_knn
                print(f"[kNN] use_knn = {self.use_knn}")
            elif key == ord('c'):
                self.current_text = ""
                print("[CLEARED] current text")
            elif key == ord('s'):
                # Save only allowed in labeling mode
                if not self.labeling_mode:
                    print("Press 'g' to enable labeling mode before saving.")
                else:
                    if self.hand_landmarks is None:
                        print("No hand detected to save. Show your hand and press 's' again.")
                    else:
                        # prompt label in terminal
                        label = input("Type label for current sign (e.g. A or HELLO): ").strip()
                        if label == "":
                            print("Empty label — canceled.")
                        else:
                            self.save_landmarks_to_csv(self.hand_landmarks.landmark, label, csv_path=self.knn_csv)
                            # reload dataset immediately
                            self.load_dataset_knn(self.knn_csv)
            # else: ignore other keys

        cap.release()
        cv2.destroyAllWindows()

def main():
    translator = SignLanguageTranslator()
    translator.run()

if __name__ == "__main__":
    main()
