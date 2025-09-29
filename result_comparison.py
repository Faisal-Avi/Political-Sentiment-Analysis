import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Data from the results
traditional_models = ['Random Forest', 'XGBoost', 'SVM', 'GNB', 'Decision Tree', 'Ensemble']
tfidf_acc = [0.7836, 0.7559, 0.7971, 0.5293, 0.6854, 0.8203]
count_acc = [0.7805, 0.7820, 0.7853, 0.5340, 0.6791, 0.8301]

bert_models = ['bn-BERT-Base', 'multiLingualBERT', 'BanglaBERT']
bert_acc = [0.8762, 0.8545, 0.9426]

# Set up the figure
plt.figure(figsize=(16, 8))

# Set positions and width for the bars
x = np.arange(len(traditional_models) + len(bert_models))
width = 0.35

# Adjust positions to group traditional models and leave space for BERT models
traditional_pos = x[:len(traditional_models)]
bert_pos = x[len(traditional_models):] + width/2

# Plot traditional models
bars1 = plt.bar(traditional_pos - width/2, tfidf_acc, width, 
                color='#1f77b4', edgecolor='black')
bars2 = plt.bar(traditional_pos + width/2, count_acc, width, 
                color='#ff7f0e', edgecolor='black')

# Plot BERT models (centered in their space)
bert_colors = ['#2ca02c', '#d62728', '#9467bd']
bars3 = plt.bar(bert_pos, bert_acc, width*1.5, 
                color=bert_colors, edgecolor='black')

# Add labels and title
plt.xlabel('Models', fontsize=12, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
plt.title('Model Performance Comparison: Traditional ML vs BERT Models', fontsize=14, pad=20)

# Set x-axis ticks and labels
plt.xticks(np.concatenate([traditional_pos, bert_pos - width/2]), 
           traditional_models + bert_models, 
           rotation=45, ha='right', fontsize=10, fontweight='bold')
plt.ylim(0, 1)

# Add grid lines
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Add separator line between traditional and BERT models
sep_pos = len(traditional_models) - 0.5
plt.axvline(x=sep_pos + 0.2, color='gray', linestyle='--', linewidth=1)

# Add text annotation for model categories
plt.text(sep_pos/2 -.2, 0.92, 'Traditional ML Models', ha='center', 
         fontsize=12, fontweight='bold')
plt.text(sep_pos + .25 + len(bert_models)/2, 0.92, 'BERT Models', ha='center', 
         fontsize=12, fontweight='bold')

# Add value labels with bold font
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.3f}',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')

# Create custom legend
legend_elements = [
    Patch(facecolor='#1f77b4', edgecolor='black', label='TF-IDF'),
    Patch(facecolor='#ff7f0e', edgecolor='black', label='Count Vectorizer'),
    #Patch(facecolor='#2ca02c', edgecolor='black', label='bn-BERT-Base'),
    #Patch(facecolor='#d62728', edgecolor='black', label='multiLingualBERT'),
    #Patch(facecolor='#9467bd', edgecolor='black', label='BanglaBERT')
]

# Position legend in upper left
plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1), 
           framealpha=1, fontsize=10)

plt.tight_layout()
plt.show()