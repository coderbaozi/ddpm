import kagglehub
import shutil
import os

def download_dataset():
    # 1. 下载数据集 (kagglehub 会先下载到缓存目录)
    print("🚀 正在通过 kagglehub 下载 'greynolan/cartoon-face'...")
    cache_path = kagglehub.dataset_download("greynolan/cartoon-face")
    print(f"✅ 下载完成，临时缓存路径: {cache_path}")
    
    # 2. 定义你的目标文件夹
    target_dir = "data"
    
    # 3. 将文件从缓存复制/移动到 data 文件夹
    try:
        print(f"📂 正在将数据保存到 '{target_dir}' 文件夹...")
        
        shutil.copytree(cache_path, target_dir, dirs_exist_ok=True)
        
        print(f"🎉 成功！数据已保存在: {os.path.abspath(target_dir)}")
        
    except Exception as e:
        print(f"❌ 保存文件时出错: {e}")

if __name__ == "__main__":
    download_dataset()