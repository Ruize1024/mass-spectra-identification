import os
import math
import traceback
from collections import defaultdict

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.spatial.distance import cosine


def background_similarity_check(data_array, max_mass, blank_path, threshold=0.95):
    if blank_path is None:
        blank_path = r'HTE_data\blank.csv'
        blank_df = pd.read_csv(blank_path, sep=',', skiprows=1)
    else:
        try:
            blank_df = pd.read_csv(blank_path, sep=',', skiprows=1)
        except Exception as e:
            blank_df = None
            print(rf'Error occurred while loading blank data file: {e}')
            traceback.print_exc()

    blank_data = blank_df[['X(Thomsons)', 'Y(Counts)']].astype(float)
    blank_data['X(Thomsons)'] = round(blank_data['X(Thomsons)']).astype(int)
    blank_data = blank_data.groupby('X(Thomsons)')['Y(Counts)'].sum().reset_index()

    blank_array = np.zeros(max_mass)
    for _, row in blank_data.iterrows():
        x_index = int(row['X(Thomsons)']) - 1
        blank_array[x_index] = row['Y(Counts)']

    cosine_similarity = 1 - cosine(data_array, blank_array)

    if cosine_similarity < threshold:
        return True
    else:
        return False


def background_suppression(ms_data, blank_path, benchmark=4):
    if blank_path is None:
        blank_path = r'HTE_data\blank.csv'
        blank_df = pd.read_csv(blank_path, sep=',', skiprows=1)
    else:
        try:
            blank_df = pd.read_csv(blank_path, sep=',', skiprows=1)
        except Exception as e:
            blank_df = None
            print(rf'Error occurred while loading blank data file: {e}')
            traceback.print_exc()

    blank_data = blank_df[['X(Thomsons)', 'Y(Counts)']].astype(float)
    blank_data['X(Thomsons)'] = round(blank_data['X(Thomsons)']).astype(int)
    blank_data = blank_data.groupby('X(Thomsons)')['Y(Counts)'].sum().reset_index()

    if (ms_data['X(Thomsons)'] == benchmark).any():
        target_blank = blank_data.loc[blank_data['X(Thomsons)'] == 4, 'Y(Counts)'].iloc[0]
        target_ms_data = ms_data.loc[ms_data['X(Thomsons)'] == 4, 'Y(Counts)'].iloc[0]

        scale_factor = target_ms_data / target_blank
        blank_data['Y(Counts)'] *= scale_factor

        merged = pd.merge(ms_data, blank_data, on='X(Thomsons)', how='left', suffixes=('_a', '_b'))
        merged['Y(Counts)_adjusted'] = np.maximum(merged['Y(Counts)_a'] - merged['Y(Counts)_b'].fillna(0), 0)

        ms_data['Y(Counts)'] = merged['Y(Counts)_adjusted']
        ms_data = ms_data[ms_data['Y(Counts)'] != 0].reset_index(drop=True)

        return ms_data

    else:
        return ms_data


def result_filtration(data_path, pred_label, path_index, threshold=5):
    pos_indices = np.where(pred_label == 1)[0]
    pos_path_index = [path_index[i] for i in pos_indices]

    print(f'\nThe number of mass spectra predicted with moiety target is {len(pos_indices)}.')

    folder_count = {}    # TODO:delete

    for folder, file in pos_path_index:    # TODO:delete
        if folder not in folder_count:    # TODO:delete
            folder_count[folder] = 0    # TODO:delete
        folder_count[folder] += 1    # TODO:delete

    print(rf'基序识别过滤后的计数：{folder_count}')    # TODO:delete

    select_path_index = []

    count = 0

    for folder_name, file_name in pos_path_index:
        all_path = os.path.join(data_path, folder_name, r'all.csv')
        df_all = pd.read_csv(all_path, sep=',', skiprows=2)    # type: ignore

        peak_num = int(file_name.split('.')[0])
        if df_all.loc[peak_num - 1, 'Area %'] >= threshold:
            select_path_index.append((folder_name, file_name))

            count += 1

    print(f'\nThe number of mass spectra to be clustered is {count}.')

    folder_count = {}    # TODO:delete

    for folder, file in select_path_index:    # TODO:delete
        if folder not in folder_count:    # TODO:delete
            folder_count[folder] = 0    # TODO:delete
        folder_count[folder] += 1    # TODO:delete

    print(rf'峰面积过滤后的计数：{folder_count}')    # TODO:delete

    return select_path_index


def adjust_points(points, min_distance):
    adjusted_points = points.copy()

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            distance = np.linalg.norm(adjusted_points.iloc[i] - adjusted_points.iloc[j])

            if distance < min_distance:
                direction = adjusted_points.iloc[i] - adjusted_points.iloc[j]
                direction /= np.linalg.norm(direction)

                shift = (min_distance - distance) / 2
                adjusted_points.iloc[i] += direction * shift
                adjusted_points.iloc[j] -= direction * shift

    return adjusted_points


def result_visualization(data_matrix, random_seed, threshold, save_path=None, min_distance=0.7, perplexity=50, learning_rate=150, max_iter=300):
    n_samples = data_matrix.shape[0]
    if perplexity >= n_samples:
        perplexity = max(1, n_samples - 1)
        print(rf'Perplexity adjusted to {perplexity} to fit the number of samples ({n_samples})')

    tsne = TSNE(n_components=2, metric='precomputed', init='random',
                perplexity=perplexity, learning_rate=learning_rate, max_iter=max_iter, random_state=random_seed)
    embedded_points_tsne = tsne.fit_transform(data_matrix)

    df_tsne = pd.DataFrame(embedded_points_tsne, columns=['Dimension 1', 'Dimension 2'])

    adjusted_points = adjust_points(df_tsne, min_distance)

    plt.figure(figsize=(12, 12))
    plt.scatter(adjusted_points.iloc[:, 0], adjusted_points.iloc[:, 1], color='#8282C6', zorder=2)

    for i in range(len(data_matrix)):
        for j in range(i + 1, len(data_matrix)):
            if math.ceil(100 * (1 - data_matrix[i, j])) / 100 >= threshold:
                plt.plot([adjusted_points.iloc[i, 0], adjusted_points.iloc[j, 0]],
                         [adjusted_points.iloc[i, 1], adjusted_points.iloc[j, 1]],
                         color='lightgray', alpha=0.7, zorder=1)

    if save_path is not None:
        plt.savefig(save_path, format='svg')
        print(f'\nVisualization figure of clustering results has been saved to {save_path}')
        plt.close()
    else:
        print('\nClustering results can be visualized through TSNE method as:')
        plt.show()


def result_clustering(data_path, data_list, max_mass, random_seed,
                      blank_path=None, save_path_txt=None, save_path_tsne=None, retention_time_threshold=0.1, similarity_threshold=0.9):
    total_ones = len(data_list)
    data_array = np.zeros((total_ones, max_mass))

    array_index = 0
    info_list = []

    for folder_name, file_name in data_list:
        file_path = os.path.join(data_path, folder_name, file_name)
        df_csv = pd.read_csv(file_path, sep=',', skiprows=1)    # type: ignore

        df_csv['Rounded_X'] = df_csv['X(Thomsons)'].round()
        df_csv = df_csv.groupby('Rounded_X', as_index=False)['Y(Counts)'].sum()
        df_csv.rename(columns={'Rounded_X': 'X(Thomsons)'}, inplace=True)
        df_csv = df_csv[['X(Thomsons)', 'Y(Counts)']]

        df_csv = background_suppression(ms_data=df_csv, blank_path=blank_path)

        for _, row in df_csv.iterrows():
            mz_index = int(row['X(Thomsons)']) - 1
            data_array[array_index, mz_index] = row['Y(Counts)']

        info_dict = {'Reaction': folder_name, 'Peak': int(file_name.split('.')[0])}
        info_list.append(info_dict)

        array_index += 1

    num_spectra = data_array.shape[0]
    similarity_matrix = np.zeros((num_spectra, num_spectra))

    for i in range(num_spectra):
        for j in range(num_spectra):
            if i != j:
                info_i = info_list[i]
                info_j = info_list[j]

                all_path_i = os.path.join(data_path, info_i['Reaction'], 'all.csv')
                all_path_j = os.path.join(data_path, info_j['Reaction'], 'all.csv')

                df_all_i = pd.read_csv(all_path_i, sep=',', skiprows=2)    # type: ignore
                df_all_j = pd.read_csv(all_path_j, sep=',', skiprows=2)    # type: ignore

                peak_num_i = info_i['Peak']
                peak_num_j = info_j['Peak']

                rt_i = float(df_all_i.loc[peak_num_i - 1, 'Center X'])
                rt_j = float(df_all_j.loc[peak_num_j - 1, 'Center X'])

                if abs(rt_i - rt_j) < retention_time_threshold:
                    similarity_matrix[i, j] = 100 * (1 - cosine(data_array[i], data_array[j]))

    edges = []
    for i in range(num_spectra):
        for j in range(i + 1, num_spectra):
            if int(math.ceil(similarity_matrix[i, j])) >= similarity_threshold * 100:
                edges.append((i, j, similarity_matrix[i, j]))

    G = nx.Graph()
    G.add_nodes_from(range(num_spectra))

    for edge in edges:
        G.add_edge(edge[0], edge[1], weight=edge[2])

    connected_components = list(nx.connected_components(G))

    labels = {}
    for idx, component in enumerate(connected_components):
        for node in component:
            labels[node] = idx + 1

    category_dict = defaultdict(list)

    for i in range(num_spectra):
        info = info_list[i]
        category = labels[i]

        folder_name = info['Reaction']
        file_name = info['Peak']
        category_dict[category].append(f'Peak {file_name} in reaction {folder_name} belongs to category {category}.\n')

    if save_path_txt is not None:
        try:
            with open(save_path_txt, 'w') as file:
                categories = sorted(category_dict.keys())

                for i, category in enumerate(categories):
                    file.writelines(category_dict[category])

                    if i != len(categories) - 1:
                        file.write('\n')

            print(f'\nClustering results have been saved to {save_path_txt}')

        except Exception as e:
            print(rf'Error occurred while saving filtration result: {e}')
            traceback.print_exc()

    else:
        pass

    categories = sorted(category_dict.keys())

    lookup_dict = {}

    for i in range(num_spectra):
        info = info_list[i]
        category = labels[i]

        peak = str(info['Peak'])
        reaction = info['Reaction']

        lookup_dict[(peak, reaction)] = category

    print('\nClustering results:')

    for category in categories:
        print(f'\n--- Category {category} ---')

        for line in category_dict[category]:
            print(line, end='')

    dist_matrix = np.zeros((num_spectra, num_spectra))

    for i in range(num_spectra):
        for j in range(num_spectra):
            if i != j:
                info_i = info_list[i]
                info_j = info_list[j]

                category_i = int(lookup_dict.get((str(info_i['Peak']), info_i['Reaction']), 'Not found'))    # type: ignore
                category_j = int(lookup_dict.get((str(info_j['Peak']), info_j['Reaction']), 'Not found'))    # type: ignore

                if category_i == category_j:
                    dist_matrix[i, j] = cosine(data_array[i], data_array[j])
                else:
                    dist_matrix[i, j] = 1

    result_visualization(data_matrix=dist_matrix, random_seed=random_seed, save_path=save_path_tsne, threshold=similarity_threshold)
