import os
import re
import signal
import traceback

import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix

from .data_analyzer import background_similarity_check, background_suppression


def dim_calculation(data_path_list):
    num_feature_list = []

    for data_path in data_path_list:
        df_data = pd.read_csv(data_path)
        num_feature = df_data['Peak_Data'].apply(lambda peak_data: max(int(pair.split(',')[0]) for pair in peak_data.split())).max()

        num_feature_list.append(num_feature)

    return max(num_feature_list)


def data_normalized(matrix, range_path):
    if range_path is None:
        range_path = r'NIST14\min_max_values.csv'
        min_max_df = pd.read_csv(range_path)
    else:
        try:
            min_max_df = pd.read_csv(range_path)
        except Exception as e:
            min_max_df = None
            print(rf'Error occurred while loading normalization file: {e}')
            traceback.print_exc()

    max_values = min_max_df['Max Value'].values
    max_values = np.where(max_values == 0, 1, max_values)
    min_values = min_max_df['Min Value'].values

    normalized_matrix = (matrix - min_values) / (max_values - min_values)

    return normalized_matrix


def load_data_to_array(data_path, label_path, name_list, max_mass, norm_path=None):
    df_data = pd.read_csv(data_path)
    data_num = len(df_data)

    data_matrix = lil_matrix((data_num, max_mass), dtype=np.int32)
    try:
        for n in range(data_num):
            peak_data_values = df_data.loc[n, 'Peak_Data'].split(' ')
            sorted_values = sorted(peak_data_values, key=lambda _item: int(_item.split(',')[1]), reverse=True)
            index_list = [int(peak_data_value.split(',')[0]) - 1 for peak_data_value in sorted_values]
            value_list = [int(peak_data_value.split(',')[1]) for peak_data_value in sorted_values]
            for index, value in zip(index_list, value_list):
                data_matrix[n, index] = value
    except Exception as e:
        print(rf'Error occurred while loading data: {e}')
        traceback.print_exc()
    data_array = data_matrix.toarray()

    label_array = np.zeros(data_num)
    for name in name_list:
        file_path = os.path.join(label_path, rf'{name}.csv')
        df_label = pd.read_csv(file_path)
        index_column = df_label.iloc[:, 0]
        for n in range(data_num):
            if n + 1 in index_column.values:
                label_array[n] = 1

    data_array = data_normalized(matrix=data_array, range_path=norm_path)

    return data_array, label_array


def load_mass_to_array(data_path, max_mass, norm_path=None, blank_path=None):
    data_list = []
    path_index = []

    sorted_folders = sorted(
        os.listdir(data_path),
        key=lambda name: (
            re.split(r'\d+', name)[0],
            tuple(map(int, re.findall(r'\d+', name)))
        )
    )

    count = 0

    for folder_name in sorted_folders:
        folder_path = os.path.join(data_path, folder_name)
        if os.path.isdir(folder_path):
            file_names = os.listdir(folder_path)

            pattern = re.compile(r'(\d+)')
            sorted_file_names = sorted(file_names, key=lambda x: int(pattern.search(x).group()) if pattern.search(x) else float('inf'))

            for file_name in sorted_file_names:
                file_path = os.path.join(folder_path, file_name)
                if file_name.endswith('.csv') and file_name != 'all.csv':
                    df_csv = pd.read_csv(file_path, sep=',', skiprows=1)

                    try:
                        ms_data = df_csv[['X(Thomsons)', 'Y(Counts)']].astype(float)
                    except ValueError:
                        print('ValueError file', file_name, 'in', folder_path.split('\\')[-1])
                        print('Some value in column X(Thomsons) or Y(Counts) cannot be transferred to float.')
                        pid = os.getpid()
                        os.kill(pid, signal.SIGTERM)
                        ms_data = None
                    except KeyError:
                        print('KeyError file', file_name, 'in', folder_path.split('\\')[-1])
                        print('There is no column index called X(Thomsons) or Y(Counts) in this file.')
                        pid = os.getpid()
                        os.kill(pid, signal.SIGTERM)
                        ms_data = None

                    ms_data['X(Thomsons)'] = round(ms_data['X(Thomsons)']).astype(int)
                    ms_data = ms_data.groupby('X(Thomsons)')['Y(Counts)'].sum().reset_index()

                    ms_array = np.zeros(max_mass)
                    for _, row in ms_data.iterrows():
                        x_index = int(row['X(Thomsons)']) - 1
                        ms_array[x_index] = row['Y(Counts)']

                    if background_similarity_check(data_array=ms_array, max_mass=max_mass, blank_path=blank_path):
                        ms_data = background_suppression(ms_data=ms_data, blank_path=blank_path)

                        max_value = ms_data['Y(Counts)'].max()
                        threshold = max_value * 0
                        ms_data = ms_data[ms_data['Y(Counts)'] >= threshold]

                        ms_data['Y(Counts)'] = round(ms_data['Y(Counts)'] * 1000 / ms_data['Y(Counts)'].max())
                        ms_data = ms_data[ms_data['Y(Counts)'] >= 1]
                        ms_data.reset_index(drop=True, inplace=True)
                        ms_data['Y(Counts)'] = ms_data['Y(Counts)'] * 10
                        ms_data.loc[ms_data['Y(Counts)'] == 10000, 'Y(Counts)'] = 9999

                        data = ''
                        for index, row in ms_data.iterrows():
                            data += f'{str(int(row.iloc[0]))},{str(int(row.iloc[1]))} '
                        last_space_index = data.rfind(' ')
                        data = data[:last_space_index] + data[last_space_index + 1:]

                        data_matrix = lil_matrix((1, max_mass), dtype=np.int32)

                        peak_data_values = data.split(' ')
                        sorted_values = sorted(peak_data_values, key=lambda _item: int(_item.split(',')[1]), reverse=True)
                        index_list = [int(peak_data_value.split(',')[0]) - 1 for peak_data_value in sorted_values]
                        value_list = [int(peak_data_value.split(',')[1]) for peak_data_value in sorted_values]
                        for index, value in zip(index_list, value_list):
                            data_matrix[0, index] = value

                        data_list_line = data_matrix.toarray().tolist()
                        data_list.append(data_list_line)

                        path_index.append((folder_name, file_name))

                        count += 1

    data_array = np.array(data_list)
    data_array = data_normalized(matrix=data_array, range_path=norm_path)

    print(rf'The number of mass spectra to be filtered is {count}.')

    folder_count = {}    # TODO:delete

    for folder, file in path_index:    # TODO:delete
        if folder not in folder_count:    # TODO:delete
            folder_count[folder] = 0    # TODO:delete
        folder_count[folder] += 1    # TODO:delete

    print(rf'去噪预过滤后的计数：{folder_count}')    # TODO:delete

    return np.squeeze(data_array), path_index
