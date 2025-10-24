# Footfall Counter

## Description
This project detects and counts people entering and exiting a defined area using **YOLOv8** for detection and **DeepSORT** for tracking. A virtual horizontal line defines the counting boundary. The system updates counts in real-time and can save the processed video with overlays.

---

## Approach
1. **Detection:** YOLOv8 detects people in each frame.  
2. **Tracking:** DeepSORT assigns consistent IDs to each detected person.  
3. **Counting:**  
   - Each person’s centroid is tracked across frames.  
   - When a centroid crosses the horizontal line:
     - **Bottom → Top:** Count as **IN**  
     - **Top → Bottom:** Count as **OUT**  
   - Prevents double counting using track state memory.  

---

## Video Source
- Example video used: [Crowd video from YouTube](https://youtu.be/WvhYuDvH17I)  
- Download command:  
```bash
yt-dlp -o "videos/input.mp4" "https://youtu.be/WvhYuDvH17I"

---

## Dependencies and Setup
1. **Create Virtual Environment:**
``` bash
python -m venv venv
2.**Activate Virtual Environment:**
```bash
# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Windows Command Prompt
.\venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
3.**Install Pytorch:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
4.**Install remaining dependencies:**
```bash
pip install ultralytics==8.3.218 opencv-python==4.11.0.86 deep-sort-realtime==1.3.2 numpy==2.3.3 matplotlib==3.10.7 yt-dlp

---

##Output

1.**Process video file:**
```bash
python main.py --source videos/input.mp4 --model weights/yolov8m.pt --line 300 --save outputs/result.mp4

2.**Use webcam:**
```bash
python main.py --source 0 --model weights/yolov8m.pt --line 300




