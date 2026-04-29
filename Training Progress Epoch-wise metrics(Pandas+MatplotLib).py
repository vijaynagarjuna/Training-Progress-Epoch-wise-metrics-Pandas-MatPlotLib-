import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = pd.read_csv('training_progress.csv')
df.columns = df.columns.str.strip()

x = np.arange(len(df['Epoch Time (s)']))
width = 0.35

plt.figure(figsize=(8,5))

plt.bar(x - width/2, df['Train Loss'], width, label='Train Loss')

plt.xlabel('Epoch Time')
plt.ylabel('Loss')
plt.title('Training Progress (Epoch-wise metrics)')
plt.xticks(x, df['Epoch Time (s)'], rotation=45)
plt.legend()

plt.show()