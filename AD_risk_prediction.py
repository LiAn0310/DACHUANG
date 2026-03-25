import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

# --- 1. 环境与数据生成 (关键优化点：数据不再完全随机) ---
# 设置中文字体
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 设置随机种子
np.random.seed(42)

# 生成 5000 条数据
n_samples = 5000
data = pd.DataFrame({
    "样本编号": np.arange(1, n_samples + 1),
    "年龄": np.random.randint(65, 85, n_samples),
    "记忆力评分": np.random.uniform(1, 10, n_samples),
    "执行功能": np.random.uniform(1, 10, n_samples),
    "定向能力": np.random.uniform(1, 10, n_samples),
    "嗅觉功能": np.random.uniform(1, 10, n_samples),
    "高血压": np.random.randint(0, 2, n_samples),
    "糖尿病": np.random.randint(0, 2, n_samples),
})

# 【核心改进】生成有逻辑规律的标签，而不是随机的
# 规律设定：如果 (记忆力差 < 4分) 或者 (年龄大 > 80岁且有高血压/糖尿病)，则标记为高危 (1)
# 这样模型才有规律可学
conditions = (
    (data['记忆力评分'] < 4) |
    ((data['年龄'] > 80) & ((data['高血压'] == 1) | (data['糖尿病'] == 1)))
)
data['AD高危标签'] = np.where(conditions, 1, 0)

# --- 2. 数据预处理 ---
X = data.drop(["样本编号", "AD高危标签"], axis=1)
y = data["AD高危标签"]

# 划分训练集和测试集 (80% 训练, 20% 验证)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 标准化 (非常重要，帮助模型收敛)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 3. 模型构建 (关键优化点：加了正则化和 Dropout) ---
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],), kernel_regularizer=l2(0.001)), # L2正则化
    Dropout(0.3), # 防止过拟合，随机关闭30%的神经元

    Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
    Dropout(0.3),

    Dense(16, activation='relu'),
    Dropout(0.2),

    Dense(1, activation='sigmoid') # 二分类输出
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- 4. 训练与回调 (关键优化点：早停法) ---
# 如果验证集准确率连续5轮不再提升，就自动停止训练
early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=100, # 设置一个大的最大轮数
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop], # 应用早停
    verbose=1
)

# --- 5. 结果可视化 ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 绘制准确率
ax1.plot(history.history['accuracy'], label='训练准确率')
ax1.plot(history.history['val_accuracy'], label='验证准确率')
ax1.set_title('模型准确率变化')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()

# 绘制损失
ax2.plot(history.history['loss'], label='训练损失')
ax2.plot(history.history['val_loss'], label='验证损失')
ax2.set_title('模型损失变化')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()

plt.tight_layout()
plt.show()

# --- 6. 最终评估 ---
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n\n最终在测试集上的准确率: {test_acc:.4f}")
print(f"最终在测试集上的损失: {test_loss:.4f}")
