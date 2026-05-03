import os
import pickle
import random
import signal
import traceback

import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import TensorDataset, DataLoader
from imblearn.under_sampling import RandomUnderSampler

from .supcon_model import ResidualNN
from .supcon_loss import SupConLoss


class MassSpectraFilter:
    def __init__(self, random_seed, max_mass,
                 l1=1e-4, l2=1e-4, lr=1e-3, scheduler_factor=0.1, scheduler_patience=5, epochs=31, batch_size=1024,
                 n_estimators=2000, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.random_seed = random_seed
        self.max_mass = max_mass

        self.l1 = l1
        self.l2 = l2
        self.lr = lr
        self.scheduler_factor = scheduler_factor
        self.scheduler_patience = scheduler_patience
        self.epochs = epochs
        self.batch_size = batch_size

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self.nn_model = None
        self.rf_model = None

    def train(self, X, y, save_path_mlp=None, save_path_rf=None, save_path_lc=None):
        data_tensor = torch.tensor(X, dtype=torch.float32)
        label_tensor = torch.tensor(y, dtype=torch.long)
        train_dataset = TensorDataset(data_tensor, label_tensor)

        g = torch.Generator()
        g.manual_seed(self.random_seed)
        train_loader = DataLoader(dataset=train_dataset, batch_size=self.batch_size, shuffle=True, generator=g)

        self.nn_model = ResidualNN(input_size=self.max_mass)
        criterion = SupConLoss()
        optimizer = optim.Adam(self.nn_model.parameters(), lr=self.lr, weight_decay=self.l2)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=self.scheduler_factor, patience=self.scheduler_patience)

        epoch_losses = []
        torch.autograd.set_detect_anomaly(False)

        print(r'Neural network model training start.')

        for epoch in range(self.epochs):
            g.manual_seed(random.randint(0, 10000))

            self.nn_model.train()
            epoch_loss = 0.0

            for i, (inputs, labels) in enumerate(train_loader):
                outputs = self.nn_model(inputs)
                outputs.unsqueeze_(1)
                loss = criterion(outputs, labels)

                l1_norm = sum(p.abs().sum() for p in self.nn_model.parameters())
                loss = loss + self.l1 * l1_norm

                if torch.isnan(loss).any():
                    print(rf'Loss becomes NaN on part {i} of epoch {epoch + 1}.')
                    pid = os.getpid()
                    os.kill(pid, signal.SIGTERM)

                optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.nn_model.parameters(), max_norm=1.0)

                optimizer.step()

                epoch_loss += loss.item()

            epoch_loss /= len(train_loader)
            epoch_losses.append(epoch_loss)

            print(rf'Epoch [{epoch}/{self.epochs - 1}], Train Loss: {epoch_loss:.4f}')

            scheduler.step(epoch_loss)

        print(r'Neural network model training finished.')

        if save_path_mlp is not None:
            try:
                torch.save(self.nn_model.state_dict(), save_path_mlp)
            except Exception as e:
                print(rf'Error occurred while saving nn model: {e}')
                traceback.print_exc()
        else:
            pass

        if save_path_lc is not None:
            try:
                MassSpectraFilter.loss_curve(loss_list=epoch_losses, save_path=save_path_lc)
            except Exception as e:
                print(rf'Error occurred while saving loss curve: {e}')
                traceback.print_exc()
        else:
            pass

        self.nn_model.eval()

        train_features = []
        train_labels = []

        with torch.no_grad():
            for inputs, labels in train_loader:
                features = self.nn_model(inputs)
                train_features.append(features)
                train_labels.append(labels)

        train_features = torch.cat(train_features)
        train_labels = torch.cat(train_labels)

        features_np_train = train_features.numpy()
        labels_np_train = train_labels.numpy()

        rus = RandomUnderSampler(sampling_strategy='auto', random_state=self.random_seed)
        features_np_train_resampled, labels_np_train_resampled = rus.fit_resample(features_np_train, labels_np_train)

        print(r'Random forest model training start.')

        self.rf_model = RandomForestClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                                          min_samples_leaf=self.min_samples_leaf, class_weight='balanced', random_state=self.random_seed)
        self.rf_model.fit(features_np_train_resampled, labels_np_train_resampled)

        print(r'Random forest model training finished.')

        if save_path_rf is not None:
            try:
                with open(save_path_rf, 'wb') as file:
                    pickle.dump(self.rf_model, file)
            except Exception as e:
                print(rf'Error occurred while saving rf model: {e}')
                traceback.print_exc()
        else:
            pass

    def predict(self, X, nn_path=None, rf_path=None):
        if nn_path is not None:
            try:
                self.nn_model = ResidualNN(input_size=self.max_mass)
                self.nn_model.load_state_dict(torch.load(nn_path, weights_only=True))
                self.nn_model.eval()
            except Exception as e:
                print(rf'Error occurred while loading nn model: {e}')
                traceback.print_exc()
        elif nn_path is None and self.nn_model is not None:
            self.nn_model.eval()
        else:
            print(r'Invalid neural network model.')
            pid = os.getpid()
            os.kill(pid, signal.SIGTERM)

        if rf_path is not None:
            try:
                with open(rf_path, 'rb') as file:
                    self.rf_model = pickle.load(file)
            except Exception as e:
                print(rf'Error occurred while loading rf model: {e}')
                traceback.print_exc()
        elif rf_path is None and self.rf_model is not None:
            pass
        else:
            print(r'Invalid random forest model.')
            pid = os.getpid()
            os.kill(pid, signal.SIGTERM)

        data_tensor = torch.tensor(X, dtype=torch.float32)
        test_dataset = TensorDataset(data_tensor)
        test_loader = DataLoader(dataset=test_dataset, batch_size=1024, shuffle=False)

        test_features = []
        with torch.no_grad():
            for (inputs,) in test_loader:
                features = self.nn_model(inputs)
                test_features.append(features)

        test_features = torch.cat(test_features)
        features_np_test = test_features.numpy()

        pred_label = self.rf_model.predict(features_np_test)
        pred_proba = self.rf_model.predict_proba(features_np_test)[:, 1]

        return pred_label, pred_proba

    @staticmethod
    def loss_curve(loss_list, save_path):
        plt.plot(loss_list, label='Train Loss', color='blue')

        plt.title('Train Loss over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.savefig(save_path, format='svg')
        plt.close()
