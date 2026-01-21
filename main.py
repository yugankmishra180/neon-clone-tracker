import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import time
import math

# ===================== SETUP =====================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

POSE_CONNECTIONS = [(11,12),(11,13),(13,15),(12,14),(14,16),
                    (11,23),(12,24),(23,24),(23,25),(24,26),
                    (25,27),(26,28)]

# ===================== MODES =====================
show_skeleton = True
show_trail = True
show_3d = True
low_mode = False
freeze = False

trail_points = []
MAX_TRAIL = 8

# ===================== 3D SETUP =====================
plt.ion()
fig = plt.figure(figsize=(6,5))
ax = fig.add_subplot(111, projection='3d')

# ===================== FUNCTIONS =====================
def get_gradient_color(t):
    hue = (t * 120) % 360
    c = 1
    x = c * (1 - abs((hue / 60) % 2 - 1))
    if hue < 60: r,g,b = c,x,0
    elif hue <120: r,g,b = x,c,0
    elif hue <180: r,g,b = 0,c,x
    elif hue <240: r,g,b = 0,x,c
    elif hue <300: r,g,b = x,0,c
    else: r,g,b = c,0,x
    return (int(r*255),int(g*255),int(b*255))

def draw_glow_line(img,p1,p2,color,thick):
    cv2.line(img,p1,p2,color,thick)
    cv2.line(img,p1,p2,(color[0]//2,color[1]//2,color[2]//2),thick+2)

def draw_glow_circle(img,c,r,color):
    cv2.circle(img,c,r,color,-1)
    cv2.circle(img,c,r//2,(255,255,255),-1)

# ===================== MAIN LOOP =====================
start_time = time.time()
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    h,w,_ = frame.shape

    if not freeze:
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    t = time.time() - start_time
    neon = get_gradient_color(t)

    glow = np.zeros_like(frame)

    if results.pose_landmarks and show_skeleton:
        landmarks = results.pose_landmarks.landmark

        pts2d = [(int((1-l.x)*w), int(l.y*h)) for l in landmarks]
        pts3d = [(1-l.x, l.y, l.z) for l in landmarks]

        # -------- DRAW SKELETON --------
        thickness = 3 if low_mode else 6
        for i,j in POSE_CONNECTIONS:
            draw_glow_line(glow, pts2d[i], pts2d[j], neon, thickness)

        for p in pts2d:
            draw_glow_circle(glow, p, 4 if low_mode else 7, neon)

        # -------- TRAIL --------
        if show_trail:
            trail_points.append(pts2d)
            if len(trail_points) > MAX_TRAIL:
                trail_points.pop(0)

            for k,frame_pts in enumerate(trail_points):
                alpha = k/len(trail_points)
                for p in frame_pts:
                    cv2.circle(glow,p,2,(int(neon[0]*alpha),
                                          int(neon[1]*alpha),
                                          int(neon[2]*alpha)),-1)

        # -------- 3D VIEW --------
        if show_3d and frame_count % (10 if low_mode else 6) == 0:
            ax.clear()
            ax.set_xlim([-1,1])
            ax.set_ylim([-1,1])
            ax.set_zlim([-1,1])
            ax.set_facecolor("black")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            for i,j in POSE_CONNECTIONS:
                xs,ys,zs = zip(pts3d[i],pts3d[j])
                ax.plot(xs,ys,zs,color=np.array(neon)/255,linewidth=2)
            plt.pause(0.001)

    frame = cv2.addWeighted(frame,0.7,glow,0.6,0)

    # -------- UI --------
    cv2.putText(frame,"1:SKELETON 2:TRAIL 3:3D 4:LOW F:FREEZE Q:QUIT",
                (10,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)

    cv2.imshow("NEON CLONE TRACKER", frame)
    frame_count += 1

    key = cv2.waitKey(1) & 0xFF
    if key == ord('1'): show_skeleton = not show_skeleton
    elif key == ord('2'): show_trail = not show_trail
    elif key == ord('3'): show_3d = not show_3d
    elif key == ord('4'): low_mode = not low_mode
    elif key == ord('f'): freeze = not freeze
    elif key == ord('q'): break

cap.release()
cv2.destroyAllWindows()
plt.ioff()
