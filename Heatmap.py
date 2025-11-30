import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("Dataset_Top25_With_Labels.csv")

#Drop label
df_corr = df.drop(columns=["Label"])

#Compute correlation matrix
corr_matrix = df_corr.corr()

#Plot heatmap
plt.figure(figsize=(16, 12))
sns.heatmap(
    corr_matrix, 
    annot=False,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap of Selected 25 Features", fontsize=18)
plt.tight_layout()
plt.show()
