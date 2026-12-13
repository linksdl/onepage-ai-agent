+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "角点检测"
skill_id = "corner-detection"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:17"
version = 1
description = "角点检测：Harris 角点（结构张量与响应函数 R）、Shi-Tomasi 改进、FAST 快速角点，定位各方向灰度变化大的稳定关键点。"
math = true
+++

# 角点检测

> **等级**：基础 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`corner-detection`

## 技能概述

角点是两条边缘的交汇处，在任意方向移动窗口都会引起灰度显著变化，因而比边缘更稳定、更易精确定位，是特征匹配、相机标定、三维重建的关键 precursor。Harris 角点用**结构张量**刻画窗口内梯度分布，通过响应函数区分角点/边缘/平坦区；FAST 则用圆周像素比较实现实时检测。

```mermaid
flowchart LR
  A[图像] --> B[计算梯度 Ix, Iy]
  B --> C[结构张量 M<br/>窗口内梯度外积和]
  C --> D[响应函数 R=det-k·trace²]
  D --> E[非极大值抑制]
  E --> F[角点位置]
```

## 关键公式

- **结构张量**：$M=\sum_{x,y} w(x,y)\begin{bmatrix}I_x^2 & I_xI_y\\ I_xI_y & I_y^2\end{bmatrix}$，两个特征值 $\lambda_1,\lambda_2$ 反映两主方向灰度变化。
- **Harris 响应**：$R=\det(M)-k\,(\mathrm{trace}(M))^2=\lambda_1\lambda_2-k(\lambda_1+\lambda_2)^2$，$R$ 大为角点，$R<0$ 为边缘，$|R|$ 小为平坦区（$k\approx0.04$）。
- **Shi-Tomasi**：$R=\min(\lambda_1,\lambda_2)$，两特征值都大才是角点。

## 三点判别

| 区域 | 特征值 | Harris R |
|---|---|---|
| 平坦 | $\lambda_1,\lambda_2$ 都小 | 小 |
| 边缘 | 一大一小 | 负 |
| 角点 | 都大 | 大 |

## 关联技能点

→ `cv-feature`、`feature-detect`、`edge-detection`、`camera-calib`

<!-- course-full-migration:hcv:lesson6:start -->

## 动手学计算机视觉 · 第6章 角点检测

```python
from utils import *

# 计算角点响应函数
def responseFunc(M):
    # 设置超参数
    k = 0.04
    
    # 计算M的行列式
    det = np.linalg.det(M)
    # 计算M的迹
    trace = np.trace(M)
    
    # 计算角点响应函数
    R = det - k * trace ** 2
    
    return R

# Harris角点检测算法
def harris_corners(src, NMS=False):
    
    # 获得输入图像的长宽
    h, w = src.shape[:2]
    
    # 将图像转为灰度图像
    gray_image = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    
    # 初始化角点矩阵
    cornerPoint = np.zeros_like(gray_image,dtype=np.float32)
    
    # 计算图像沿横轴和纵轴的梯度
    grad = np.zeros((h, w, 2), dtype=np.float32)
    # x轴梯度
    grad[:,:,0] = cv2.Sobel(gray_image, cv2.CV_16S, 1, 0)
    # y轴梯度
    grad[:,:,1] = cv2.Sobel(gray_image, cv2.CV_16S, 0, 1)
    
    # 计算黑塞矩阵内元素的值，此时的值是求和的结果，即M矩阵的元素
    Ixx = grad[:,:,0] ** 2
    Iyy = grad[:,:,1] ** 2
    Ixy = grad[:,:,0] * grad[:,:,1]
     
    # 计算窗口内黑塞矩阵元素的值，窗函数使用高斯函数
    Ixx = cv2.GaussianBlur(Ixx, (3, 3), sigmaX=2)
    Iyy = cv2.GaussianBlur(Iyy, (3, 3), sigmaX=2)
    Ixy = cv2.GaussianBlur(Ixy, (3, 3), sigmaX=2)
    
    for i in range(gray_image.shape[0]):
        for j in range(gray_image.shape[1]):
            
            # 构建M矩阵
            struture_matrix = [[Ixx[i][j], Ixy[i][j]], 
                               [Ixy[i][j], Iyy[i][j]]]

            # 计算角点响应函数
            R = responseFunc(struture_matrix)
            cornerPoint[i][j] = R

    # 非最大抑制
    corners = np.zeros_like(gray_image, dtype=np.float32)
    threshold = 0.01
    
    # 返回所有角点响应的最大值
    maxValue = np.max(cornerPoint)
    
    # 我们将角点响应函数的阈值设定为 threshold * maxValue
    
    for i in range(cornerPoint.shape[0]):
        for j in range(cornerPoint.shape[1]):
            
            # 如果进行NMS操作
            if NMS:
                # 当前角点响应值大于阈值，同时也是邻居周围的最大值
                if cornerPoint[i][j] > threshold * maxValue and \
                    cornerPoint[i][j] == np.max(
                    cornerPoint[max(0, i - 1):min(i + 1, h - 1), 
                    max(0, j - 1):min(j + 1, w - 1)]):
                    
                    corners[i][j] = 255
            else:
                # 当前角点响应值大于阈值
                if cornerPoint[i][j] > threshold * maxValue:
                    corners[i][j] = 255
                    
    # 返回检测到的角点
    return corners
```

```python
# 图像素材来自opencvpython网站
img = cv2.imread('sudoku.png')

plt.imshow(img[:, :, ::-1])
plt.axis('off')
plt.title('Original Input')
plt.show()

response = harris_corners(img)
img[response == 255] = [0, 0, 255]
plt.imshow(img[:, :, ::-1])
plt.axis('off')
plt.title('Harris Corner Response')
plt.show()
```

<!-- course-full-migration:hcv:lesson6:end -->
