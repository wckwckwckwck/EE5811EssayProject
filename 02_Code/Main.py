import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows 优先；macOS/Linux 替换为对应字体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示为方块的问题（可选但推荐）

def image_processing_pipeline(image_path):
    """
    完整的图像处理流程：降噪、边缘检测、直线识别和倾斜角分析
    """
    
    # 1. 读取图片
    print("1. 读取图片...")
    image = cv2.imread(image_path)
    if image is None:
        print("错误：无法读取图片")
        return
    
    original = image.copy()
    
    # 2. 转换为灰度图并降噪
    print("2. 转换为灰度图并降噪...")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 多种降噪方法结合
    # 中值滤波 - 去除椒盐噪声
    denoised = cv2.medianBlur(gray, 5)
    # 高斯滤波 - 平滑图像
    denoised = cv2.GaussianBlur(denoised, (5, 5), 0)
    # 非局部均值去噪 - 更高级的降噪方法
    denoised = cv2.fastNlMeansDenoising(denoised, None, 10, 7, 21)
    
    # 3. 二值化处理，只保留黑白信息
    print("3. 二值化处理...")
    # 自适应阈值处理，适应不同光照条件
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # 4. 边缘检测
    print("4. 边缘检测...")
    # Canny边缘检测
    edges = cv2.Canny(denoised, 50, 150, apertureSize=3)
    
    # 计算边缘信息统计
    edge_pixels = np.sum(edges > 0)
    total_pixels = edges.shape[0] * edges.shape[1]
    edge_density = (edge_pixels / total_pixels) * 100
    
    print(f"边缘像素数量: {edge_pixels}")
    print(f"边缘密度: {edge_density:.2f}%")
    
    # 5. 直线检测
    print("5. 直线检测...")
    # 使用HoughLinesP检测直线
    lines = cv2.HoughLinesP(
        edges, 
        rho=1, 
        theta=np.pi/180, 
        threshold=50, 
        minLineLength=50, 
        maxLineGap=10
    )
    
    if lines is None:
        print("未检测到直线")
        return
    
    print(f"检测到直线数量: {len(lines)}")
    
    # 6. 计算直线角度并可视化
    print("6. 计算直线角度...")
    angles = []
    line_image = original.copy()
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        
        # 在图像上绘制检测到的直线
        cv2.line(line_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        # 计算直线角度（度）
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        angles.append(angle)
    
    angles = np.array(angles)
    
    # 7. 角度聚类分析
    print("7. 角度聚类分析...")
    if len(angles) > 1:
        # 准备数据用于聚类
        X = angles.reshape(-1, 1)
        
        # 使用K-means聚类，尝试2-4个簇
        best_score = -np.inf
        best_k = 2
        best_labels = None
        best_centers = None
        
        for k in range(2, min(5, len(angles))):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            centers = kmeans.cluster_centers_
            
            # 选择包含最多直线的簇
            largest_cluster_size = max([np.sum(labels == i) for i in range(k)])
            
            if largest_cluster_size > best_score:
                best_score = largest_cluster_size
                best_k = k
                best_labels = labels
                best_centers = centers
        
        # 找到包含最多直线的簇
        cluster_sizes = [np.sum(best_labels == i) for i in range(best_k)]
        main_cluster_idx = np.argmax(cluster_sizes)
        main_angle = best_centers[main_cluster_idx][0]
        
        print(f"聚类数量: {best_k}")
        print(f"各簇角度中心: {[center[0] for center in best_centers]}")
        print(f"各簇直线数量: {cluster_sizes}")
        print(f"主要倾斜角度: {main_angle:.2f}°")
        
        # 8. 可视化结果
        print("8. 生成可视化结果...")
        plt.figure(figsize=(15, 10))
        
        # 原始图像
        plt.subplot(2, 3, 1)
        plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        plt.title('原始图像')
        plt.axis('off')
        
        # 灰度图
        plt.subplot(2, 3, 2)
        plt.imshow(gray, cmap='gray')
        plt.title('灰度图像')
        plt.axis('off')
        
        # 降噪后图像
        plt.subplot(2, 3, 3)
        plt.imshow(denoised, cmap='gray')
        plt.title('降噪后图像')
        plt.axis('off')
        
        # 二值化图像
        plt.subplot(2, 3, 4)
        plt.imshow(binary, cmap='gray')
        plt.title('二值化图像')
        plt.axis('off')
        
        # 边缘检测结果
        plt.subplot(2, 3, 5)
        plt.imshow(edges, cmap='gray')
        plt.title(f'边缘检测 (密度: {edge_density:.2f}%)')
        plt.axis('off')
        
        # 直线检测结果
        plt.subplot(2, 3, 6)
        plt.imshow(cv2.cvtColor(line_image, cv2.COLOR_BGR2RGB))
        plt.title(f'直线检测 ({len(lines)}条直线)\n主要倾斜角: {main_angle:.2f}°')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # 9. 角度分布直方图
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.hist(angles, bins=30, alpha=0.7, color='blue', edgecolor='black')
        plt.axvline(main_angle, color='red', linestyle='--', linewidth=2, 
                   label=f'主要角度: {main_angle:.2f}°')
        plt.xlabel('角度 (度)')
        plt.ylabel('直线数量')
        plt.title('直线角度分布')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        colors = ['red', 'blue', 'green', 'orange']
        for i in range(best_k):
            cluster_angles = angles[best_labels == i]
            plt.hist(cluster_angles, bins=20, alpha=0.6, color=colors[i % len(colors)],
                    label=f'簇 {i+1}: {best_centers[i][0]:.2f}°')
        plt.xlabel('角度 (度)')
        plt.ylabel('直线数量')
        plt.title('聚类后的角度分布')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return {
            'edge_count': edge_pixels,
            'edge_density': edge_density,
            'line_count': len(lines),
            'angles': angles,
            'main_tilt_angle': main_angle,
            'clusters': best_k,
            'cluster_angles': [center[0] for center in best_centers],
            'cluster_sizes': cluster_sizes
        }
    
    else:
        print("直线数量不足，无法进行聚类分析")
        return None

# 使用示例
if __name__ == "__main__":
    # 替换为您的图片路径
    image_path = "1.jpg"  # 请替换为实际图片路径
    
    # 运行处理流程
    result = image_processing_pipeline(image_path)
    
    if result:
        print("\n=== 最终结果 ===")
        print(f"边缘密度: {result['edge_density']:.2f}%")
        print(f"检测到直线数量: {result['line_count']}")
        print(f"图片主要倾斜角度: {result['main_tilt_angle']:.2f}°")
        print(f"角度聚类数量: {result['clusters']}")
        print(f"各簇角度: {[f'{angle:.2f}°' for angle in result['cluster_angles']]}")