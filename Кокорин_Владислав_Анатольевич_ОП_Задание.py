import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Получение Dataset: генерация численных данных

rng = np.random.default_rng()

numbers = rng.integers(-10000, 10001, size=1000)

clean_numbers = []

for value in numbers:
    if value < -10000 or value > 10000:
        continue

    if not isinstance(value, (int, np.integer)):
        continue

    clean_numbers.append(value)

series = pd.Series(clean_numbers, name="Исходные значения")

print("Первые 5 элементов Series:")
print(series.head())
print("\nПocлeдниe 5 элементов Series:")
print(series.tail())

print(f"\nPaзмep Series: {series.shape[0]} элементов")
print(f"Тип данных: {series.dtype}")

print(f"Количество пропущенных значений (NaN): {series.isna().sum()}")

# 2. Расчёт стандартных числовых характеристик

min_value = series.min()
max_value = series.max()
sum_value = series.sum()

# Количество значений, которые имеют повторы
duplicated_values_count = series.duplicated(keep=False).sum()

# Среднеквадратическое отклонение
mean_value = series.mean()
variance = sum((x - mean_value) ** 2 for x in series) / len(series)
std_deviation = math.sqrt(variance)

# 3. Вывод результатов в консоль

print("Индивидуальное задание «SimpleAnalysis»")
print("----------------------------------------")
print(f"Количество чисел в наборе данных: {len(series)}")
print(f"Минимальное значение: {min_value}")
print(f"Максимальное значение: {max_value}")
print(f"Сумма чисел: {sum_value}")
print(f"Количество значений, которые повторяются: {duplicated_values_count}")
print(f"Среднеквадратическое отклонение: {std_deviation:.2f}")

# 4. Визуализация исходных данных: линейный график

plt.figure(figsize=(12, 6))
plt.plot(series.index, series.values)
plt.title("Линейный график исходного набора данных")
plt.xlabel("Индекс элемента")
plt.ylabel("Значение")
plt.grid(True)
plt.show()

# 5. Округление значений до сотен по математическому правилу

def round_to_hundreds(value):
    return int(math.copysign(math.floor(abs(value) / 100 + 0.5) * 100, value))

rounded_series = series.apply(round_to_hundreds)


# 6. Построение гистограммы округлённых значений

plt.figure(figsize=(12, 6))
plt.hist(
    rounded_series,
    bins=np.arange(-10100, 10200, 100),
    edgecolor="black"
)
plt.title("Гистограмма значений, округлённых до сотен")
plt.xlabel("Округлённые значения")
plt.ylabel("Количество элементов")
plt.grid(True)
plt.show()


# 7. Формирование DataFrame

sorted_ascending = np.sort(series.values)
sorted_descending = np.sort(series.values)[::-1]

dataframe = pd.DataFrame({
    "Исходные значения": series.values,
    "Сортировка по возрастанию": sorted_ascending,
    "Сортировка по убыванию": sorted_descending
})

print("\nПepвыe 10 строк DataFrame:")
print(dataframe.head(10))

# 8. Визуализация промежуточного анализа

plt.figure(figsize=(12, 6))

plt.plot(
    dataframe.index,
    dataframe["Сортировка по возрастанию"],
    label="По возрастанию"
)

plt.plot(
    dataframe.index,
    dataframe["Сортировка по убыванию"],
    label="По убыванию"
)

plt.title("Сравнение отсортированных значений")
plt.xlabel("Индекс элемента")
plt.ylabel("Значение")
plt.legend()
plt.grid(True)
plt.show()