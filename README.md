# Clustering_Academic_Project_TMP
Nutrition-based segmentation of 74 breakfast cereals using K-Means, DBSCAN and Hierarchical clustering. K-Means and Hierarchical reveal four segments (light, sweet, hearty and super fortified), while DBSCAN flags six unusual cereals. Includes data cleaning, cluster profiling, healthier swap suggestions and business recommendations.
# Cereal Product Segmentation using Clustering

An unsupervised learning project that groups breakfast cereals by their nutritional profiles. It is implemented in three ways, using K-Means, DBSCAN and Hierarchical clustering.

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Tech Stack](#tech-stack)
4. [Repository Contents](#repository-contents)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Data Preparation](#data-preparation)
7. [Implementation 1: K-Means Clustering](#implementation-1-k-means-clustering)
8. [Implementation 2: DBSCAN Clustering](#implementation-2-dbscan-clustering)
9. [Implementation 3: Hierarchical Clustering](#implementation-3-hierarchical-clustering)
10. [Comparison of the Three Approaches](#comparison-of-the-three-approaches)
11. [Key Insights and Outcome](#key-insights-and-outcome)
12. [Business Recommendations](#business-recommendations)
13. [Limitations](#limitations)

## Problem Statement

In the food industry, understanding the nutritional profiles of products such as cereals, and how they group together, can inform product development, marketing and consumer choices. The objective is to identify distinct segments of cereals based on their nutrition, so that manufacturers, marketers and health professionals can understand the market and tailor their strategies.

## Dataset

The data is read from `cereal.csv`, with 74 cereals and 7 columns.

| Column | Description | Used for clustering |
| --- | --- | --- |
| `Cereal Name` | Name of the cereal | No |
| `Manufacturer` | Manufacturer of the cereal | No |
| `Calories` | Calories | Yes |
| `Protein (g)` | Protein in grams | Yes |
| `Fat` | Fat content | Yes |
| `Sugars` | Sugar content | Yes |
| `Vitamins and Minerals` | Vitamin and mineral level | Yes |

## Tech Stack

- Language: Python
- Data analysis: pandas, NumPy, SciPy
- Visualization: Matplotlib, Seaborn
- Clustering: scikit-learn (`KMeans`, `DBSCAN`, `AgglomerativeClustering`), SciPy hierarchical clustering
- Preprocessing and projection: `StandardScaler`, PCA

## Repository Contents

| Notebook | Contents |
| --- | --- |
| K-Means notebook | Choosing k, final segments, healthier swaps, feature importance and model demonstration |
| DBSCAN notebook | Parameter tuning, outlier analysis, outlier confidence and model demonstration |
| Hierarchical notebook | Linkage comparison, dendrogram, cluster map, segment profiles and comparison with K-Means |

## Exploratory Data Analysis

| Nutrient | Observation |
| --- | --- |
| Calories | Mostly 100 to 120, with a few low and high values |
| Protein | Right-skewed; generally 1 to 3 g |
| Fat | Right-skewed; mostly 0 to 2 g |
| Sugars | Widely spread, up to 15 g |
| Vitamins and Minerals | Only three values: 0 (8 cereals), 25 (60 cereals) and 100 (6 cereals) |

Relationships between nutrients:

- Calories rise with sugar (0.55) and fat (0.43).
- Protein and sugar move in opposite directions, so sweeter cereals tend to offer less protein.
- No pair is very strongly correlated, so all five nutrients add information.

## Data Preparation

1. Each row is one cereal; all 74 names are unique.
2. There are no empty cells. One impossible value, a sugar value of -1 for Quaker Oatmeal, is treated as missing and replaced with the median (6 g).
3. The name and manufacturer columns are excluded from clustering.
4. The five nutrients are standardized with `StandardScaler`, since all three methods rely on distances.

## Implementation 1: K-Means Clustering

K-Means divides the data into a chosen number (k) of clusters by assigning each point to its nearest centroid.

### Exploration

Models with k = 2, 3 and 4 are first built and compared using box plots and cluster center heatmaps. These early models include the -1 sugar value, which is corrected before the final model.

### Choosing k

| k | Inertia | Silhouette | Davies-Bouldin | Stability | Smallest cluster |
| --- | --- | --- | --- | --- | --- |
| 2 | 266.5 | 0.274 | 1.432 | 0.78 | 36 |
| 3 | 203.9 | 0.327 | 1.107 | 0.76 | 6 |
| 4 | 161.1 | 0.327 | 1.010 | 0.77 | 6 |
| 5 | 132.2 | 0.330 | 1.057 | 0.79 | 6 |
| 6 | 110.6 | 0.342 | 0.965 | 0.81 | 4 |

k = 7 has the highest silhouette score (0.351) but creates a cluster of only 2 cereals. k = 4 is chosen because it is consistent with the elbow method, keeps at least 6 cereals in every cluster and is easy to explain.

### Final segments (k = 4, 50 random starts)

| Segment | Cereals | Calories | Protein (g) | Fat | Sugars | Vitamins and Minerals |
| --- | --- | --- | --- | --- | --- | --- |
| Light and Low Sugar | 31 | 92.9 | 2.7 | 0.4 | 3.2 | 20.2 |
| Sweet Treats | 23 | 111.7 | 1.7 | 0.9 | 11.7 | 25.0 |
| Rich and Hearty | 14 | 118.6 | 3.2 | 2.4 | 7.3 | 21.4 |
| Super Fortified | 6 | 116.7 | 2.7 | 0.8 | 6.3 | 100.0 |

### Which nutrient drives the segments

Each nutrient is removed in turn and the clustering repeated. A lower similarity to the final clusters means the nutrient matters more.

| Removed nutrient | Similarity to final clusters |
| --- | --- |
| Sugars | 0.37 |
| Fat | 0.58 |
| Vitamins and Minerals | 0.66 |
| Calories | 0.75 |
| Protein | 0.91 |

### Model demonstration

| New cereal | Predicted segment |
| --- | --- |
| Fibre Flakes | Light and Low Sugar |
| Choco Stars | Sweet Treats |
| Nutty Granola | Rich and Hearty |
| Vita Max | Super Fortified |

### Optional stacking classifier

A stacking classifier (Logistic Regression, KNN and Random Forest) learns to predict the K-Means segments, with about 97% cross-validated accuracy. Logistic Regression alone scores about 99%, so stacking adds no real benefit. These scores show how well the classifiers copy the K-Means labels, not that the segments are correct.

## Implementation 2: DBSCAN Clustering

DBSCAN groups densely packed points and labels isolated points as noise (outliers).

### Parameter selection

A range of `eps` and `min_samples` values is tested and checked with a k-distance plot.

| Setting | Value |
| --- | --- |
| `eps` | 1.8 |
| `min_samples` | 3 |
| Silhouette score | 0.343 (highest found: 0.345) |

`min_samples = 3` is preferred so that a pair of cereals cannot form a cluster.

### Groups found

| Group | Cereals | Profile |
| --- | --- | --- |
| Mainstream Cereals | 64 | Typical nutrition, about 105 calories and 7 g sugar |
| Fortified Cereals | 4 | Vitamins and minerals at 100, with less sugar (3.8 g) |
| Unusual Cereals | 6 | Outliers that are unusual for different reasons |

### Why each outlier is unusual

| Cereal | Reason |
| --- | --- |
| 100% Natural Bran | Very high fat |
| All-Bran with Extra Fiber | Very low calories and no sugar |
| Cheerios | Very high protein |
| Special K | Very high protein |
| Just Right Fruit & Nut | High calories with full fortification |
| Total Raisin Bran | High calories and sugar with full fortification |

Across 15 parameter settings, five of these are outliers every time. All-Bran with Extra Fiber is an outlier in 80% of them.

### Model demonstration

A new cereal joins a cluster only if it lies within `eps` of a core point.

| New cereal | Predicted group |
| --- | --- |
| Honey Rings | Mainstream Cereals |
| Vita Flakes | Fortified Cereals |
| Mega Granola | Unusual Cereals |
| Pure Fibre | Unusual Cereals |

## Implementation 3: Hierarchical Clustering

Hierarchical clustering merges similar cereals step by step into a tree, shown as a dendrogram. It is implemented with both SciPy and scikit-learn.

### Linkage comparison (4 clusters)

| Linkage | Cophenetic correlation | Silhouette | Cluster sizes |
| --- | --- | --- | --- |
| Ward | 0.545 | 0.305 | 25, 25, 18, 6 |
| Complete | 0.500 | 0.175 | 43, 23, 5, 3 |
| Average | 0.818 | 0.309 | 64, 6, 3, 1 |
| Single | 0.679 | 0.278 | 66, 6, 1, 1 |

Ward linkage is chosen because it gives the most balanced and useful groups. Average linkage follows the original distances best but places 64 cereals in one cluster.

### Segments

| Segment | Cereals | What defines it |
| --- | --- | --- |
| Light and Lean | 25 | Lowest calories (91), fat (0.2 g) and sugar (3 g) |
| Sweet Treats | 25 | Most sugar (11.5 g) and least protein (1.7 g) |
| Hearty Protein | 18 | Most protein (3.6 g) and fat (1.9 g) |
| Super Fortified | 6 | Vitamins and minerals at 100 |

### Model demonstration

Hierarchical clustering cannot predict new data, so each new cereal is assigned to the nearest segment center. This rule matches the original clustering for 96% of the 74 cereals. The four test cereals join Light and Lean, Sweet Treats, Hearty Protein and Super Fortified as expected.

## Comparison of the Three Approaches

| Aspect | K-Means | DBSCAN | Hierarchical |
| --- | --- | --- | --- |
| Method | Nearest centroid | Density | Step-by-step merging |
| Number of clusters | Chosen in advance (4) | Found from the data (2) | Chosen from the dendrogram (4) |
| Outliers identified | No | Yes (6) | No |
| Silhouette score | 0.327 | 0.343 | 0.305 |
| Best suited for | Clear market segments | Finding unusual products | Seeing relationships between cereals |

The silhouette scores are not directly comparable, because DBSCAN's score treats outliers as a group.

K-Means and Hierarchical clustering agree well: 66 of the 74 cereals fall in matching groups (agreement score 0.74). Most differences are between the hearty and light segments.

## Key Insights and Outcome

Outcome: a clear nutritional segmentation of cereals, a list of unusual products, a healthier swap recommender and a way to place new cereals.

Insights:

- Four segments are practical for this market: light, sweet, hearty and super fortified.
- Sugar is the strongest driver of the K-Means segments.
- Most cereals are nutritionally similar, forming one dense group under DBSCAN.
- All 6 Nabisco cereals fall in the light segment.
- Only General Mills and Kelloggs have super fortified cereals.
- General Mills and Kelloggs have the most Sweet Treats.

### Healthier swaps

| Current cereal | Suggested alternative | Sugar change |
| --- | --- | --- |
| Froot Loops | Wheaties Honey Gold | 13 g to 8 g |
| Mueslix Crispy Blend | Nutri-Grain Almond-Raisin | 13 g to 7 g |
| Total Raisin Bran | Fortified alternatives | 14 g to 3 g |

## Business Recommendations

| Segment | For manufacturers | For marketers | For health professionals and consumers |
| --- | --- | --- | --- |
| Light | Add protein to strengthen the range | Promote as an everyday light choice | Suitable when cutting sugar, fat or calories |
| Hearty | Develop a lower-fat, high-protein option | Target people wanting a filling breakfast | Watch calories and portion size |
| Sweet | Reduce sugar and add protein | Position as a taste-led treat | Eat in moderation and compare swaps |
| Super Fortified | Explore a low-sugar fortified product | Lead with vitamins and minerals | Fortified does not mean low sugar |

Priority actions:

- Start reformulation with the Sweet Treats segment.
- Test demand for a high-protein, low-sugar, low-fat cereal.
- Manufacturers without a fortified cereal can study that gap.

## Limitations

- The dataset is small (74 cereals) and has only five nutrients.
- Fibre, sodium, serving weight, price and sales data are not included.
- Cluster separation is modest, so the segments overlap to some extent.
- DBSCAN results change with `eps` and `min_samples`.
- The recommendations are based on nutrition only and have not been tested with consumers.
