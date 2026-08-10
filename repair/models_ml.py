from sklearn.neighbors import KNeighborsRegressor
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR



class AutoRegressiveRepair:
    def __init__(self, window_size=10, lookback=5):
        self.window_size = window_size
        self.lookback = lookback
        self.scaler = StandardScaler()
        self.is_trained = False

    def create_features(self, audio_segment):
        features = []
        for i in range(self.lookback, len(audio_segment)):
            feature = audio_segment[i - self.lookback:i]
            features.append(feature)
        return np.array(features)

    def train(self, clean_audio):
        batch_size, seq_len = clean_audio.shape
        X_train = []
        y_train = []

        for i in range(batch_size):
            audio = clean_audio[i]

            for start in range(0, seq_len - self.window_size, self.window_size // 2):
                end = start + self.window_size
                window = audio[start:end]

                if len(window) > self.lookback:
                    X_window = self.create_features(window)
                    y_window = window[self.lookback:]

                    X_train.extend(X_window)
                    y_train.extend(y_window)

        X_train = np.array(X_train)
        y_train = np.array(y_train)

        self.model = LinearRegression()
        self.model.fit(X_train, y_train)
        self.is_trained = True

        print(f"训练完成，样本数: {len(X_train)}")
        return self

    def repaired(self, damaged_audio, max_iter=10):

        repaired = damaged_audio.copy()
        batch_size, seq_len = damaged_audio.shape

        for batch_idx in range(batch_size):
            audio = repaired[batch_idx]
            damage_mask = (audio == 0)

            if not np.any(damage_mask):
                continue

            for iteration in range(max_iter):
                damage_indices = np.where(damage_mask)[0]

                for idx in damage_indices:
                    if idx < self.lookback:
                        if idx + self.lookback < seq_len:
                            context = audio[idx + 1:idx + self.lookback + 1]
                            if len(context) == self.lookback:
                                prediction = self.model.predict([context])[0]
                                audio[idx] = prediction
                    else:
                        context = audio[idx - self.lookback:idx]
                        if not np.any(context == 0):
                            prediction = self.model.predict([context])[0]
                            audio[idx] = prediction

                remaining_damage = np.sum(audio[damage_mask] == 0)
                if remaining_damage == 0:
                    break

            repaired[batch_idx] = audio

        return repaired




class KNNAudioRepair:
    def __init__(self, n_neighbors=5, window_size=10, lookback=5):
        self.n_neighbors = n_neighbors
        self.window_size = window_size
        self.lookback = lookback
        self.scaler = StandardScaler()
        self.is_trained = False

    def create_training_samples(self, clean_audio):
        batch_size, seq_len = clean_audio.shape
        X_train = []
        y_train = []

        for i in range(batch_size):
            audio = clean_audio[i]

            for start in range(0, seq_len - self.window_size, 2):  # 步长为2避免过采样
                window = audio[start:start + self.window_size]

                # 为窗口内的每个点创建样本（除了前lookback个点）
                for pos in range(self.lookback, len(window)):
                    # 特征：前lookback个点
                    features = window[pos - self.lookback:pos]
                    target = window[pos]

                    X_train.append(features)
                    y_train.append(target)

        return np.array(X_train), np.array(y_train)

    def train(self, clean_audio):
        X_train, y_train = self.create_training_samples(clean_audio)
        print(f"训练样本数: {len(X_train)}")

        X_scaled = self.scaler.fit_transform(X_train)

        self.model = KNeighborsRegressor(
            n_neighbors=self.n_neighbors,
            weights='distance'
        )
        self.model.fit(X_scaled, y_train)
        self.is_trained = True


    def repaired(self, damaged_audio, max_iter=3):

        repaired = damaged_audio.copy()
        batch_size, seq_len = damaged_audio.shape

        for batch_idx in range(batch_size):
            audio = repaired[batch_idx]
            damage_mask = (audio == 0)

            if not np.any(damage_mask):
                continue

            for iteration in range(max_iter):
                damage_indices = np.where(damage_mask)[0]
                repaired_count = 0

                for idx in damage_indices:
                    if idx < self.lookback:
                        if idx + self.lookback < seq_len:
                            context = audio[idx + 1:idx + self.lookback + 1]
                            if not np.any(context == 0):  # 确保上下文完整
                                context_scaled = self.scaler.transform([context])
                                prediction = self.model.predict(context_scaled)[0]
                                audio[idx] = prediction
                                repaired_count += 1
                    else:
                        context = audio[idx - self.lookback:idx]
                        if not np.any(context == 0):
                            context_scaled = self.scaler.transform([context])
                            prediction = self.model.predict(context_scaled)[0]
                            audio[idx] = prediction
                            repaired_count += 1

                damage_mask = (audio == 0)
                if np.sum(damage_mask) == 0:
                    break

                print(f"批次 {batch_idx}, 迭代 {iteration}: 修复了 {repaired_count} 个点")

            repaired[batch_idx] = audio

        return repaired





class SVRAudioRepair:
    def __init__(self, window_size=10, lookback=5, kernel='rbf', C=1.0):
        self.window_size = window_size
        self.lookback = lookback
        self.kernel = kernel
        self.C = C
        self.scaler = StandardScaler()
        self.is_trained = False

    def create_training_samples(self, clean_audio):
        batch_size, seq_len = clean_audio.shape
        X_train = []
        y_train = []

        for i in range(batch_size):
            audio = clean_audio[i]

            for start in range(0, seq_len - self.window_size, 3):
                window = audio[start:start + self.window_size]

                for pos in range(self.lookback, len(window)):
                    features = window[pos - self.lookback:pos]
                    target = window[pos]

                    X_train.append(features)
                    y_train.append(target)

        return np.array(X_train), np.array(y_train)

    def train(self, clean_audio):
        X_train, y_train = self.create_training_samples(clean_audio)

        if len(X_train) > 10000:
            indices = np.random.choice(len(X_train), 10000, replace=False)
            X_train = X_train[indices]
            y_train = y_train[indices]

        X_scaled = self.scaler.fit_transform(X_train)

        self.model = SVR(kernel=self.kernel, C=self.C, epsilon=0.1)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True

        print(f"SVR训练完成，样本数: {len(X_train)}")
        return self

    def repaired(self, damaged_audio, max_iter=3):

        repaired = damaged_audio.copy()
        batch_size, seq_len = damaged_audio.shape

        for batch_idx in range(batch_size):
            audio = repaired[batch_idx]
            damage_mask = (audio == 0)

            for iteration in range(max_iter):
                damage_indices = np.where(damage_mask)[0]

                for idx in damage_indices:
                    if idx >= self.lookback:
                        context = audio[idx - self.lookback:idx]
                        if not np.any(context == 0):
                            context_scaled = self.scaler.transform([context])
                            prediction = self.model.predict(context_scaled)[0]
                            audio[idx] = prediction

                damage_mask = (audio == 0)
                if np.sum(damage_mask) == 0:
                    break

            repaired[batch_idx] = audio

        return repaired
