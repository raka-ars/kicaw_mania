import cv2
import mediapipe as mp
import math
import os
import pygame


class DualHandMotionCatPlayer:
    def __init__(
        self,
        camera_index=0,
        video_path="kicaw.mp4",
        audio_path="kicaw.mp3",
        right_motion_threshold=3,
        left_still_threshold=8,
        on_frames_threshold=3,
        off_frames_threshold=5
    ):
        self.camera_index = camera_index
        self.video_path = video_path
        self.audio_path = audio_path
        self.right_motion_threshold = right_motion_threshold
        self.left_still_threshold = left_still_threshold

        # smoothing
        self.on_frames_threshold = on_frames_threshold
        self.off_frames_threshold = off_frames_threshold
        self.video_active = False
        self.valid_frame_count = 0
        self.invalid_frame_count = 0
        self.prev_video_active = False

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.prev_positions = {}

        # audio init
        pygame.mixer.init()
        self.audio_loaded = False

        if os.path.exists(self.audio_path):
            try:
                pygame.mixer.music.load(self.audio_path)
                self.audio_loaded = True
            except Exception as e:
                print(f"[ERROR] Gagal load audio: {e}")
        else:
            print(f"[WARNING] File audio tidak ditemukan: {self.audio_path}")

    def calculate_hand_center(self, hand_landmarks, frame_w, frame_h):
        xs = []
        ys = []

        for lm in hand_landmarks.landmark:
            xs.append(int(lm.x * frame_w))
            ys.append(int(lm.y * frame_h))

        center_x = int(sum(xs) / len(xs))
        center_y = int(sum(ys) / len(ys))
        return center_x, center_y

    def distance(self, p1, p2):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def update_video_state(self, raw_trigger):
        if raw_trigger:
            self.valid_frame_count += 1
            self.invalid_frame_count = 0

            if not self.video_active and self.valid_frame_count >= self.on_frames_threshold:
                self.video_active = True
        else:
            self.invalid_frame_count += 1
            self.valid_frame_count = 0

            if self.video_active and self.invalid_frame_count >= self.off_frames_threshold:
                self.video_active = False

        return self.video_active

    def sync_audio_with_video_state(self, show_video):
        # transisi OFF -> ON
        if show_video and not self.prev_video_active:
            if self.audio_loaded:
                try:
                    pygame.mixer.music.play(-1)  # loop terus selama trigger aktif
                except Exception as e:
                    print(f"[ERROR] Gagal memutar audio: {e}")

        # transisi ON -> OFF
        if not show_video and self.prev_video_active:
            if self.audio_loaded:
                pygame.mixer.music.stop()

        self.prev_video_active = show_video

    def run(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

        if not cap.isOpened():
            print("[ERROR] Kamera tidak bisa dibuka.")
            return

        if not os.path.exists(self.video_path):
            print(f"[ERROR] File video tidak ditemukan: {self.video_path}")
            cap.release()
            return

        cap_video = cv2.VideoCapture(self.video_path)

        if not cap_video.isOpened():
            print("[ERROR] Gagal membuka video.")
            cap.release()
            return

        print("[INFO] Kamera aktif. Tekan 'q' untuk keluar.")
        print("[INFO] Mode realtime halus aktif.")
        print("[INFO] Video + audio muncul saat tangan kanan bergerak dan tangan kiri diam.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Gagal membaca frame dari kamera.")
                break

            frame = cv2.flip(frame, 1)
            frame_h, frame_w, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)

            current_positions = {
            }
            movement_info = {
                "Left": None,
                "Right": None
            }

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    label = handedness.classification[0].label
                    cx, cy = self.calculate_hand_center(hand_landmarks, frame_w, frame_h)
                    current_positions[label] = (cx, cy)

                    self.mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )

                    cv2.circle(frame, (cx, cy), 10, (0, 255, 255), -1)
                    cv2.putText(
                        frame,
                        f"{label} ({cx},{cy})",
                        (cx - 60, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

                    if label in self.prev_positions:
                        dist = self.distance(self.prev_positions[label], current_positions[label])
                        movement_info[label] = dist

            left_move = movement_info["Left"]
            right_move = movement_info["Right"]

            if left_move is not None:
                cv2.putText(
                    frame,
                    f"Move Left : {left_move:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if left_move < self.left_still_threshold else (0, 0, 255),
                    2
                )

            if right_move is not None:
                cv2.putText(
                    frame,
                    f"Move Right: {right_move:.1f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if right_move > self.right_motion_threshold else (0, 0, 255),
                    2
                )

            left_detected = "Left" in current_positions
            right_detected = "Right" in current_positions

            left_is_still = left_move is not None and left_move < self.left_still_threshold
            right_is_moving = right_move is not None and right_move > self.right_motion_threshold

            raw_trigger = left_detected and right_detected and left_is_still and right_is_moving
            show_video = self.update_video_state(raw_trigger)

            # sinkron audio dengan state video
            self.sync_audio_with_video_state(show_video)

            status_text = "Tampilkan kedua tangan"
            status_color = (255, 255, 255)

            if left_detected and right_detected:
                status_text = "Dua tangan terdeteksi"
                status_color = (0, 255, 255)

            if left_detected and right_detected and not left_is_still:
                status_text = "Tangan kiri harus diam"
                status_color = (0, 0, 255)

            if left_detected and right_detected and left_is_still and not right_is_moving:
                status_text = "Gerakkan tangan kanan"
                status_color = (0, 255, 255)

            if show_video:
                ret_v, frame_v = cap_video.read()

                if not ret_v:
                    cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret_v, frame_v = cap_video.read()

                if ret_v:
                    frame_v = cv2.resize(frame_v, (frame_w, frame_h))
                    display = frame_v
                else:
                    display = frame

                status_text = "VIDEO + AUDIO ON"
                status_color = (0, 255, 0)
            else:
                display = frame
                if raw_trigger:
                    status_text = "Trigger terdeteksi..."
                    status_color = (0, 255, 0)

            cv2.putText(
                display,
                status_text,
                (10, frame_h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2
            )

            cv2.putText(
                display,
                f"Raw Trigger : {raw_trigger}",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"Video Active: {show_video}",
                (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"OnCount : {self.valid_frame_count}",
                (10, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"OffCount: {self.invalid_frame_count}",
                (10, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Realtime Hand Trigger", display)

            self.prev_positions = current_positions.copy()

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        if self.audio_loaded:
            pygame.mixer.music.stop()

        cap.release()
        cap_video.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()


if __name__ == "__main__":
    app = DualHandMotionCatPlayer(
        camera_index=0,
        video_path="kicaw.mp4",
        audio_path="kicaw.mp3",
        right_motion_threshold=3,
        left_still_threshold=8,
        on_frames_threshold=3,
        off_frames_threshold=5
    )
    app.run()