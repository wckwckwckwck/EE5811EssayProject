import cv2
import numpy as np
import matplotlib.pyplot as plt


## para 

LIMIT_LEN = 6

# -------------------------- 1. 生成测试图像（含平行直线，可替换为自定义图像） --------------------------
def generate_test_image():
    """生成包含多组平行直线的测试图像（白色背景，黑色直线）"""
    # 创建500x500的白色空白图像
    img = np.ones((500, 500), dtype=np.uint8) * 255
    
    # 绘制第一组平行直线（θ≈30°，斜率固定）
    # 直线1: (50, 100) → (400, 350)
    cv2.line(img, (50, 100), (400, 350), 0, 2)
    # 直线2: (100, 50) → (450, 300)（与直线1平行）
    cv2.line(img, (100, 50), (450, 300), 0, 2)
    
    # 绘制第二组平行直线（θ≈120°，斜率固定）
    # 直线3: (50, 400) → (400, 150)
    cv2.line(img, (50, 400), (400, 150), 0, 2)
    # 直线4: (100, 450) → (450, 200)（与直线3平行）
    cv2.line(img, (100, 450), (450, 200), 0, 2)
    
    # 绘制一条孤立直线（θ≈75°，无平行线）
    cv2.line(img, (200, 50), (300, 450), 0, 2)
    
    return img

# -------------------------- 2. 霍夫变换检测直线并提取(ρ, θ) --------------------------
def detect_lines_with_hough(img):
    """
    对图像进行霍夫直线变换，返回所有直线的(ρ, θ)列表（θ转换为角度）
    参数：
        img: 输入灰度图像
    返回：
        lines_params: 列表，每个元素为(ρ, θ_deg)，θ_deg为角度（°）
        raw_lines: OpenCV霍夫变换原始输出（ρ: 像素，θ: 弧度）
    """
    # 步骤1：边缘检测（Canny）—— 霍夫变换的前置处理
    edges = cv2.Canny(img, 50, 150, apertureSize=3)
    
    # 步骤2：霍夫直线变换（标准霍夫变换）
    # 参数说明：
    # rho: 距离精度（像素），theta: 角度精度（弧度），threshold: 检测阈值（投票数）
    rho = 1
    theta = np.pi / 180  # 1°精度
    threshold = 100
    raw_lines = cv2.HoughLines(edges, rho, theta, threshold)
    
    # 步骤3：解析(ρ, θ)并转换θ为角度（方便可视化）
    lines_params = []
    if raw_lines is not None:
        for line in raw_lines:
            ρ, θ_rad = line[0]  # ρ: 距离原点的像素距离；θ_rad: 弧度（0~π）
            θ_deg = np.rad2deg(θ_rad)  # 转换为角度（0~180°）
            lines_params.append((ρ, θ_deg))
    
    return lines_params, raw_lines, edges

# -------------------------- 3. 可视化结果 --------------------------
def plot_results(img, edges, lines_params, raw_lines):
    """
    绘制3个子图：
    1. 原始图像+检测到的直线
    2. 边缘检测结果
    3. (ρ, θ)散点图（标注平行直线的θ点）
    """
    # 设置中文字体（避免标注中文乱码，无需可注释）
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建画布（1行3列，尺寸适配）
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    
    # ---------------- 子图1：原始图像 + 检测到的直线 ----------------
    ax1.imshow(img, cmap='gray')
    ax1.set_title('hough transform', fontsize=12)
    ax1.axis('off')
    
    # 绘制检测到的直线（还原霍夫变换的直线到图像）
    if raw_lines is not None:
        for line in raw_lines:
            ρ, θ_rad = line[0]
            a = np.cos(θ_rad)
            b = np.sin(θ_rad)
            x0 = a * ρ
            y0 = b * ρ
            # 延长直线以适配图像显示
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            ax1.plot([x1, x2], [y1, y2], color='red', linewidth=1.5)
    
    # ---------------- 子图2：Canny边缘检测结果 ----------------
    ax2.imshow(edges, cmap='gray')
    ax2.set_title('Input \n(preliminary with filter and greying)', fontsize=12)
    ax2.axis('off')
    
    # ---------------- 子图3：(ρ, θ)散点图 + 平行直线标注 ----------------
    # 提取ρ和θ数组
    ρ_list = [p for p, θ in lines_params]
    θ_list = [θ for p, θ in lines_params]
    if len(ρ_list) > 300:
        ρ_list = ρ_list[0 : LIMIT_LEN * 2]
        θ_list = θ_list[0 : LIMIT_LEN * 2]
        
    # 绘制散点图
    ax3.scatter(θ_list, ρ_list, color='blue', s=50, label='line(ρ, θ)')
    ax3.set_xlabel('θ (angle/°)', fontsize=10)
    ax3.set_ylabel('ρ (distribute)', fontsize=10)
    ax3.set_title('line', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    # 识别并标注平行直线的θ值（平行直线θ相同，因为法线方向一致）
    # 统计θ的出现频次，找出重复的θ（平行直线特征）
    θ_counts = {}
    for θ in θ_list:
        # 角度四舍五入到1位小数（避免浮点误差）
        θ_rounded = round(θ, 1)
        θ_counts[θ_rounded] = θ_counts.get(θ_rounded, 0) + 1
    
    # 标注出现次数≥2的θ（平行直线）
    for θ_rounded, count in θ_counts.items():
        if count >= 2:
            # 找到该θ对应的所有ρ值
            ρ_matched = [p for p, θ in lines_params if round(θ, 1) == θ_rounded] 
            if len(ρ_matched) > LIMIT_LEN:
                ρ_matched = ρ_matched[0 : LIMIT_LEN]
            # 标注每个点
            for ρ in ρ_matched:
                ax3.annotate(
                    f'θ={θ_rounded}°',
                    xy = (θ_rounded, ρ),
                    xytext = (θ_rounded, ρ),  # 标注位置偏移
                    arrowprops = dict(arrowstyle='->', color='red', lw=1),
                    fontsize = 5,
                    color = 'blue',
                    weight = 'bold'
                )
    
    ax3.legend(loc='best')
    
    # 调整布局并显示
    plt.tight_layout()
    plt.show()

# -------------------------- 主函数：执行全流程 --------------------------
if __name__ == '__main__':
    # 步骤1：生成测试图像
    test_img = generate_test_image()
    image_path = "1.jpg"  # 请替换为实际图片路径

    ## real image 
    test_img = cv2.imread(image_path)
    # 步骤2：霍夫变换检测直线
     # 步骤2：霍夫变换检测直线
    lines_params, raw_lines, edges = detect_lines_with_hough(test_img)
    # 打印检测到的直线参数（方便调试）
    print("检测到的直线(ρ, θ)参数：")
    for i, (ρ, θ) in enumerate(lines_params):
        print(f"直线{i+1}: ρ={ρ:.2f}像素, θ={θ:.1f}°")
    
    # 步骤3：可视化结果
    plot_results(test_img, edges, lines_params, raw_lines)
