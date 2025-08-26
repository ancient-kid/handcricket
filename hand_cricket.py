import cv2
import mediapipe as mp
import random
import time
from enum import Enum

# --- Setup ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
# We will get the frame dimensions dynamically instead of setting them
# cap.set(3, 1280)
# cap.set(4, 720)

# --- Game States ---
class GameState(Enum):
    START_SCREEN = 1
    PLAYER_BATTING = 2
    AI_BATTING = 3
    INNING_BREAK = 4
    BALL_COOLDOWN = 5
    GAME_OVER = 6

# --- Game Variables ---
current_state = GameState.START_SCREEN
player_score = 0
ai_score = 0
player_runs_this_inning = 0
ai_runs_this_inning = 0
timer_start_time = 0
last_player_choice = -1
last_ai_choice = -1

# --- NEW, ROBUST Helper Function: Decode Gesture ---
def decode_gesture(hand_landmarks, handedness):
    tip_ids = [4, 8, 12, 16, 20] # Landmarks for fingertips
    finger_status = [0, 0, 0, 0, 0] # [Thumb, Index, Middle, Ring, Pinky]
    
    # Logic for all fingers except the thumb
    for i in range(1, 5):
        # A finger is considered "up" if its tip is higher (lower y-coordinate) than the joint two positions below it.
        if hand_landmarks.landmark[tip_ids[i]].y < hand_landmarks.landmark[tip_ids[i] - 2].y:
            finger_status[i] = 1

    # Special logic for the thumb
    is_right_hand = handedness.classification[0].label == 'Right'
    # The thumb is "up" if its tip's x-coordinate is further from the center of the hand than the joint two positions below it.
    if is_right_hand:
        # For a right hand, a lower x-coordinate means the thumb is extended outwards
        if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0] - 2].x:
            finger_status[0] = 1
    else: # Left Hand
        # For a left hand, a higher x-coordinate means the thumb is extended outwards
        if hand_landmarks.landmark[tip_ids[0]].x > hand_landmarks.landmark[tip_ids[0] - 2].x:
            finger_status[0] = 1

    # Decode the gesture based on the finger status pattern
    if finger_status == [0, 1, 0, 0, 0]: return 1
    elif finger_status == [0, 1, 1, 0, 0]: return 2
    elif finger_status == [0, 1, 1, 1, 0]: return 3
    elif finger_status == [0, 1, 1, 1, 1]: return 4
    elif finger_status == [1, 1, 1, 1, 1]: return 5
    elif finger_status == [1, 0, 0, 0, 0]: return 6
    elif finger_status == [1, 1, 0, 0, 0]: return 7
    elif finger_status == [1, 1, 1, 0, 0]: return 8
    elif finger_status == [0, 0, 0, 0, 1]: return 9
    # A fist is when all fingertips are lower than the joints two positions below them.
    elif sum(finger_status) == 0: return 10
    else: return 0 # Unrecognized gesture

def reset_game():
    global current_state, player_score, ai_score, player_runs_this_inning, ai_runs_this_inning
    global last_player_choice, last_ai_choice
    current_state = GameState.START_SCREEN
    player_score, ai_score, player_runs_this_inning, ai_runs_this_inning = 0, 0, 0, 0
    last_player_choice, last_ai_choice = -1, -1

# --- NEW, DYNAMIC UI Drawing Function ---
def draw_ui(frame):
    h, w, _ = frame.shape
    # Side panel for scores and info
    info_panel_width = int(w * 0.35)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (info_panel_width, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Helper function to put text on the screen
    def draw_text(text, y_pos, font_size=1, color=(255, 255, 255), thickness=2):
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_size, thickness)[0]
        cv2.putText(frame, text, (int((info_panel_width - text_size[0]) / 2), y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_size, color, thickness)
    
    # Helper for centered text on the main screen
    def draw_centered_text(text, y_pos, font, size, color, thickness):
        text_size = cv2.getTextSize(text, font, size, thickness)[0]
        cv2.putText(frame, text, (int((w - text_size[0]) / 2), y_pos), font, size, color, thickness)

    if current_state == GameState.START_SCREEN:
        draw_centered_text("HAND CRICKET", int(h * 0.35), cv2.FONT_HERSHEY_TRIPLEX, 2.5, (0, 255, 255), 3)
        draw_centered_text("Show 5 to Start", int(h * 0.5), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        draw_centered_text("You will bat first", int(h * 0.6), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

    elif current_state in [GameState.PLAYER_BATTING, GameState.AI_BATTING, GameState.BALL_COOLDOWN]:
        batting_status = "YOU ARE BATTING" if player_score == 0 else "AI IS BATTING"
        draw_text(batting_status, 50, 1, (0, 255, 255))

        if batting_status == "YOU ARE BATTING":
            draw_text(f"Your Score: {player_runs_this_inning}", 100)
            draw_text("Set a Target", 150)
            draw_text("Show your number", h - 100, 0.9, (0, 255, 255))
            draw_text("(1-10)", h - 60, 0.9, (0, 255, 255))
        else:
            draw_text(f"AI Score: {ai_runs_this_inning}", 100)
            draw_text(f"Target: {player_score + 1}", 150)
            draw_text("Show number to bowl", h - 100, 0.9, (0, 255, 255))

        if last_player_choice != -1:
            draw_text(f"You Showed: {last_player_choice}", 250, 1, (0, 255, 0))
            draw_text(f"AI Showed: {last_ai_choice}", 300, 1, (0, 0, 255))
        
        if current_state == GameState.BALL_COOLDOWN:
            time_left = 3 - (time.time() - timer_start_time)
            draw_centered_text(f"Next ball in {int(time_left)+1}...", int(h * 0.6), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)

    elif current_state == GameState.INNING_BREAK:
        draw_centered_text("OUT!", int(h * 0.45), cv2.FONT_HERSHEY_TRIPLEX, 4, (0, 0, 255), 4)
        time_left = 5 - (time.time() - timer_start_time)
        draw_centered_text(f"Next inning in {int(time_left)+1}", int(h * 0.6), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    elif current_state == GameState.GAME_OVER:
        winner = "YOU" if player_score > ai_score else "THE AI"
        draw_centered_text("GAME OVER", int(h * 0.45), cv2.FONT_HERSHEY_TRIPLEX, 2, (0, 255, 255), 3)
        draw_centered_text(f"{winner} WON!", int(h * 0.55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        draw_centered_text("Show 5 to Play Again", int(h * 0.65), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# --- Main Game Loop ---
while True:
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1)

    player_choice = 0
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    if results.multi_hand_landmarks:
        for hand_num, hand_landmarks in enumerate(results.multi_hand_landmarks):
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            handedness = results.multi_handedness[hand_num]
            player_choice = decode_gesture(hand_landmarks, handedness)

    # Game Logic
    if current_state == GameState.START_SCREEN and player_choice == 5:
        current_state = GameState.PLAYER_BATTING
    elif current_state == GameState.PLAYER_BATTING and player_choice in range(1, 11):
        ai_choice = random.randint(1, 10)
        last_player_choice, last_ai_choice = player_choice, ai_choice
        if player_choice == ai_choice:
            player_score = player_runs_this_inning
            current_state = GameState.INNING_BREAK
            timer_start_time = time.time()
        else:
            player_runs_this_inning += player_choice
            current_state = GameState.BALL_COOLDOWN
            timer_start_time = time.time()
    elif current_state == GameState.AI_BATTING and player_choice in range(1, 11):
        ai_choice = random.randint(1, 10)
        last_player_choice, last_ai_choice = player_choice, ai_choice
        if player_choice == ai_choice:
            ai_score = ai_runs_this_inning
            current_state = GameState.GAME_OVER
        else:
            ai_runs_this_inning += ai_choice
            if player_score > 0 and ai_runs_this_inning > player_score:
                ai_score = ai_runs_this_inning
                current_state = GameState.GAME_OVER
            else:
                current_state = GameState.BALL_COOLDOWN
                timer_start_time = time.time()
    elif current_state == GameState.BALL_COOLDOWN and time.time() - timer_start_time > 3:
        last_player_choice, last_ai_choice = -1, -1
        current_state = GameState.PLAYER_BATTING if player_score == 0 else GameState.AI_BATTING
    elif current_state == GameState.INNING_BREAK and time.time() - timer_start_time > 5:
        last_player_choice, last_ai_choice = -1, -1
        current_state = GameState.AI_BATTING
    elif current_state == GameState.GAME_OVER and player_choice == 5:
        reset_game()

    draw_ui(frame)
    cv2.imshow("Hand Cricket Game", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()