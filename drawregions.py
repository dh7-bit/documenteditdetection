import cv2
def drawregions(image,regions):
    for region in regions:
     x, y, w, h = region['bbox']
     cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 255), 3)  # yellow for merged regions
     text = f"CNN:{region['cnn_score']:.2f} Noise:{region['noise_score']:.2f}"
    
     text_x = x
     text_y = max(0, y - 5)  # 

     cv2.putText(image, text, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)  

cv2.waitKey(0)
cv2.destroyAllWindows()