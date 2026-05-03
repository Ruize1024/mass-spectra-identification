import os

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.error')


def molecule_check(index, smiles, query_moiety):
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is not None and molecule.HasSubstructMatch(query_moiety):
            return {'Index': index, 'SMILES': Chem.MolToSmiles(molecule)}
    except Exception as e:
        print(e)

    return None


def label_generator(name_list, moiety_list, data_path, save_path):
    df_data = pd.read_csv(data_path)
    os.makedirs(save_path, exist_ok=True)

    for name, moiety in zip(name_list, moiety_list):
        moiety = Chem.MolFromSmarts(moiety)
        index_smiles_pair = df_data.iloc[:, [0, 1]].values

        match_list = []
        for index, smiles in index_smiles_pair:
            if pd.notnull(smiles):
                match_result = molecule_check(index=index, smiles=smiles, query_moiety=moiety)
                if match_result is not None:
                    match_list.append(match_result)

        df_match = pd.DataFrame(match_list)

        output_path = os.path.join(save_path, rf'{name}.csv')
        df_match.to_csv(output_path, index=False)

        print(rf'Labels for {name} moiety have been saved to {output_path}')
