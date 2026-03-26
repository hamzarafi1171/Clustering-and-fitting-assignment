
#  Clustering and Fitting Assignment
# Dataset: World Bank Country Indicators (GDP per capita, CO2 emissions, life expectancy, population) across world regions.


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as ss
import seaborn as sns
from matplotlib.colors import ListedColormap
from scipy.optimize import curve_fit
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler


# Creates a relational scatter plot of GDP per capita vs CO2 emissions  per capita, coloured by world region.
def plot_relational_plot(df):
    
    fig, ax = plt.subplots(dpi=144, figsize=(9, 6))

    regions = df['region'].unique()
    palette = sns.color_palette('Set1', len(regions))

    for i, region in enumerate(sorted(regions)):
        mask = df['region'] == region
        ax.scatter(
            df.loc[mask, 'gdp_per_capita'],
            df.loc[mask, 'co2_per_capita'],
            label=region,
            color=palette[i],
            alpha=0.75,
            edgecolors='white',
            linewidths=0.4,
            s=60
        )

    ax.set_xlabel('GDP per Capita (USD)', fontsize=11)
    ax.set_ylabel('CO\u2082 Emissions per Capita (tonnes)', fontsize=11)
    ax.set_title('GDP per Capita vs CO\u2082 Emissions by Region', fontsize=13)
    ax.legend(title='Region', fontsize=9, title_fontsize=9)
    ax.set_xscale('log')
    plt.tight_layout()
    plt.savefig('relational_plot.png', dpi=144)
    plt.close()
    return


# Creates a horizontal bar chart showing mean CO2 emissions per capita  grouped by world region.
def plot_categorical_plot(df):
      

    fig, ax = plt.subplots(dpi=144, figsize=(8, 5))

    region_means = (
        df.groupby('region')['co2_per_capita']
        .mean()
        .sort_values(ascending=True)
    )

    palette = sns.color_palette('Set2', len(region_means))
    region_means.plot(
        kind='barh',
        ax=ax,
        color=palette,
        edgecolor='white'
    )

    ax.set_xlabel('Mean CO\u2082 Emissions per Capita (tonnes)', fontsize=11)
    ax.set_ylabel('Region', fontsize=11)
    ax.set_title('Mean CO\u2082 Emissions per Capita by Region', fontsize=13)
    plt.tight_layout()
    plt.savefig('categorical_plot.png', dpi=144)
    plt.close()
    return


# Creates a lower-triangle correlation heatmap for numeric columns
def plot_statistical_plot(df):
    
    fig, ax = plt.subplots(dpi=144, figsize=(7, 6))

    numeric_cols = [
        'gdp_per_capita', 'co2_per_capita',
        'life_expectancy', 'population'
    ]
    corr = df[numeric_cols].corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))

    sns.heatmap(
        corr,
        ax=ax,
        mask=mask,
        vmin=-1,
        vmax=1,
        cmap='RdBu',
        annot=True,
        fmt='.2f',
        linewidths=0.5
    )

    ax.set_title('Correlation Heatmap of Country Indicators', fontsize=13)
    plt.tight_layout()
    plt.savefig('statistical_plot.png', dpi=144)
    plt.close()
    return

# Computes the four main statistical moments for a given column.
def statistical_analysis(df, col: str):

    mean = df[col].mean()
    stddev = df[col].std()
    skew = ss.skew(df[col].dropna())
    excess_kurtosis = ss.kurtosis(df[col].dropna())
    return mean, stddev, skew, excess_kurtosis

# Cleans and inspects the raw dataframe.
def preprocessing(df):
    
    print("=== Head ===")
    print(df.head())
    print("\n=== Tail ===")
    print(df.tail())
    print("\n=== Describe ===")
    print(df.describe())

    numeric_cols = [
        'gdp_per_capita', 'co2_per_capita',
        'life_expectancy', 'population'
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    print("\n=== Correlation Matrix ===")
    print(df[numeric_cols].corr())

    return df

# Prints a formatted summary of the four statistical moments for a column and interprets the skewness and kurtosis values.
def writing(moments, col):
       
    print(f'\nFor the attribute {col}:')
    print(
        f'Mean = {moments[0]:.2f}, '
        f'Standard Deviation = {moments[1]:.2f}, '
        f'Skewness = {moments[2]:.2f}, and '
        f'Excess Kurtosis = {moments[3]:.2f}.'
    )

    # Interpret skewness
    if moments[2] > 2:
        skew_desc = 'right skewed'
    elif moments[2] < -2:
        skew_desc = 'left skewed'
    else:
        skew_desc = 'not skewed'

    # Interpret excess kurtosis
    if moments[3] > 1:
        kurt_desc = 'leptokurtic'
    elif moments[3] < -1:
        kurt_desc = 'platykurtic'
    else:
        kurt_desc = 'mesokurtic'

    print(f'The data was {skew_desc} and {kurt_desc}.')
    return


#  Performs KMeans clustering on two chosen columns using the silhouette score and elbow method to determine optimal k.
def perform_clustering(df, col1, col2):

    # Fits KMeans with n clusters and returns the silhouette score and inertia (WCSS).
    def one_silhouette_inertia(n, xy):

        kmeans = KMeans(n_clusters=n, n_init=20, random_state=42)
        kmeans.fit(xy)
        _score = silhouette_score(xy, kmeans.labels_)
        _inertia = kmeans.inertia_
        return _score, _inertia

    # Plots the elbow (WCSS vs k) curve and marks the best k chosen  by the silhouette score
    def plot_elbow_method(min_k, max_k, wcss, best_n):
       
        fig, ax = plt.subplots(dpi=144, figsize=(7, 4))
        ax.plot(range(min_k, max_k + 1), wcss, 'kx-')
        ax.scatter(
            best_n,
            wcss[best_n - min_k],
            marker='o',
            color='red',
            facecolors='none',
            s=80
        )
        ax.set_xlabel('k')
        ax.set_xlim(min_k, max_k)
        ax.set_ylabel('WCSS')
        ax.set_title('Elbow Method for Optimal k')
        plt.tight_layout()
        plt.savefig('elbow_plot.png', dpi=144)
        plt.close()
        return

    # Gather and scale the data
    df_clust = df[[col1, col2]].copy()
    scaler = RobustScaler()
    norm = scaler.fit_transform(df_clust)

    #Find best number of clusters: silhouette + elbow
    min_k, max_k = 2, 10
    wcss = []
    best_n, best_score = None, -np.inf

    for n in range(min_k, max_k + 1):
        score, inertia = one_silhouette_inertia(n, norm)
        wcss.append(inertia)
        if score > best_score:
            best_n = n
            best_score = score
        print(f'{n:2g} clusters silhouette score = {score:.2f}')

    print(f'Best number of clusters = {best_n}')
    plot_elbow_method(min_k, max_k, wcss, best_n)

    #Fit KMeans with best k
    kmeans = KMeans(n_clusters=best_n, n_init=20, random_state=42)
    kmeans.fit(norm)
    labels = kmeans.labels_

    # Inverse-transform to original scale for plotting (lecture step)
    data = scaler.inverse_transform(norm)
    cen = scaler.inverse_transform(kmeans.cluster_centers_)
    xkmeans = cen[:, 0]
    ykmeans = cen[:, 1]
    cenlabels = kmeans.predict(kmeans.cluster_centers_)

    return labels, data, xkmeans, ykmeans, cenlabels


#  Plots the clustered data as a scatter plot with estimated cluster centres marked
def plot_clustered_data(labels, data, xkmeans, ykmeans, centre_labels):

    colours = plt.cm.Set1(np.linspace(0, 1, len(np.unique(labels))))
    cmap = ListedColormap(colours)

    fig, ax = plt.subplots(dpi=144, figsize=(8, 6))
    s = ax.scatter(
        data[:, 0], data[:, 1],
        c=labels, cmap=cmap,
        marker='o', label='Data',
        alpha=0.8, edgecolors='white', linewidths=0.3
    )
    ax.scatter(
        xkmeans, ykmeans,
        c=centre_labels, cmap=cmap,
        marker='x', s=150,
        linewidths=2.5, label='Estimated Centres'
    )

    cbar = fig.colorbar(s, ax=ax)
    cbar.set_ticks(np.unique(labels))
    ax.set_xlabel('GDP per Capita (USD)', fontsize=11)
    ax.set_ylabel('CO\u2082 per Capita (tonnes)', fontsize=11)
    ax.set_title('KMeans Clustering: GDP vs CO\u2082 per Capita', fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('clustering.png', dpi=144)
    plt.close()
    return

# Exponential growth model
def exponential(t, n0, g):
    return n0 * np.exp(g * t)

# Fits an exponential model to GDP per capita as a function of life expectancy using scipy.optimize.curve_fit
def perform_fitting(df, col1, col2):

    df_fit = df[[col1, col2]].dropna().copy()

    # Normalise x to avoid numerical issues
    x_raw = df_fit[col1].values
    y_raw = df_fit[col2].values
    x_offset = x_raw.min()
    x_norm = x_raw - x_offset

    # Fit exponential model; p0 chosen from rough inspection of data
    p, cov = curve_fit(exponential, x_norm, y_raw, p0=(500.0, 0.05),
                       maxfev=10000)
    sigma = np.sqrt(np.diag(cov))

    print(f'\nFitting: {col2} = n0 * exp(g * ({col1} - {x_offset:.1f}))')
    print(f'  n0 = {p[0]:.4f} +/- {sigma[0]:.4f}')
    print(f'  g  = {p[1]:.4f} +/- {sigma[1]:.4f}')

    # Dense prediction range for plotting the fitted curve
    x_dense_norm = np.linspace(x_norm.min(), x_norm.max(), 300)
    y_pred = exponential(x_dense_norm, *p)

    # Uncertainty band via multivariate normal sampling 
    sample_params = ss.multivariate_normal.rvs(
        mean=p, cov=cov, size=1000, random_state=42
    )
    y_uncertainties = np.std(
        exponential(x_dense_norm[:, np.newaxis],
                    sample_params[:, 0],
                    sample_params[:, 1]),
        axis=1
    )

    # Pack into arrays expected by plot_fitted_data
    data = np.column_stack([x_raw, y_raw])
    # x carries [dense_x_original, lower_band, upper_band] for plotting
    x_dense_orig = x_dense_norm + x_offset
    x = np.column_stack([x_dense_orig, y_uncertainties])
    y = y_pred

    return data, x, y

 # Plots the original scatter data with the exponential fit curve and  uncertainty band (1-sigma, shaded)
def plot_fitted_data(data, x, y):
      
    x_dense = x[:, 0]
    y_unc = x[:, 1]

    fig, ax = plt.subplots(dpi=144, figsize=(8, 6))
    ax.scatter(
        data[:, 0], data[:, 1],
        color='steelblue', alpha=0.7,
        edgecolors='white', linewidths=0.4,
        label='Data', zorder=3
    )
    ax.plot(x_dense, y, 'k-', linewidth=2, label='Exponential Fit', zorder=4)
    ax.fill_between(
        x_dense,
        y - y_unc,
        y + y_unc,
        color='gray', alpha=0.35, label=r'$\pm 1\sigma$ uncertainty'
    )

    ax.set_xlabel('Life Expectancy (years)', fontsize=11)
    ax.set_ylabel('GDP per Capita (USD)', fontsize=11)
    ax.set_title('Exponential Fit: GDP per Capita vs Life Expectancy',
                 fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('fitting.png', dpi=144)
    plt.close()
    return

 # Main entry point. Loads data, runs preprocessing, generates all plots,  computes statistics, and performs clustering and fitting.
def main():
   
    df = pd.read_csv('data.csv')
    df = preprocessing(df)

    # Column chosen for the four statistical moments
    col = 'co2_per_capita'

    # Three required plots
    plot_relational_plot(df)
    plot_statistical_plot(df)
    plot_categorical_plot(df)

    # Statistical moments
    moments = statistical_analysis(df, col)
    writing(moments, col)

    # Clustering: GDP per capita vs CO2 per capita 
    clustering_results = perform_clustering(
        df, 'gdp_per_capita', 'co2_per_capita'
    )
    plot_clustered_data(*clustering_results)

    # Fitting: life expectancy -> GDP per capita (exponential)
    fitting_results = perform_fitting(
        df, 'life_expectancy', 'gdp_per_capita'
    )
    plot_fitted_data(*fitting_results)

    return


main()