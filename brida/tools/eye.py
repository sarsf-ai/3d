import os,sys
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../'
sys.path.insert(0,ROOT+'src')
import face,cv2,numpy as np
c=lambda im:cv2.resize(im[(262-203)*20:(298-203)*20,(478-463)*20:(560-463)*20].astype(np.uint8),(1640,720))
r=cv2.imread(ROOT+'work/'+'eye.png')
cv2.imwrite(ROOT+'work/'+'eyec.png',np.vstack([c(face.ART),c(face.paint()),r]))
