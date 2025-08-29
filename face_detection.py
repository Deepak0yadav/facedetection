import cv2 as cv 
face_detector=cv.CascadeClassifier(cv.data.haarcascades+"haarcascade_frontalface_default.xml") 
video_capture=cv.VideoCapture(0)
def detect_face(vid):
      gray_image=cv.cvtColor(vid,cv.COLOR_BGR2GRAY)
      faces=face_detector.detectMultiScale(gray_image,1.3,5)
      for (x,y,w,h) in faces:
            cv.rectangle(vid,(x, y), (x + w, y + h), (0, 255, 0), 4)
      return faces

while True:
      _,frame=video_capture.read()
      faces=detect_face(frame)
      cv.imshow("Video",frame)
      if cv.waitKey(1) & 0xFF == ord('q'):
            break

            

