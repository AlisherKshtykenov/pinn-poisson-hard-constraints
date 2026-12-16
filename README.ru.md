# Жёсткие и мягкие граничные условия в PINN: неоднородное уравнение Пуассона

[English](README.md) · [Руководство к защите](defense/GUIDE.ru.md) · [Слайды](defense/slides.pdf) · [Отчёт PDF](defense/report.pdf) · [Отчёт](REPORT.ru.md) · [Ноутбук](notebooks/pinn_poisson.ipynb)

Задача описывает стационарный перенос тепла в неоднородном материале:

```
-div(k grad u) = f  на [0,1]^2,   u = 0 на границе,   k = 1 + x + z
u*(x, z) = sin(pi x) sin(pi z)
```

Мягкая PINN добавляет граничное условие в функцию потерь. Жёсткая PINN строит решение как `x(1-x) z(1-z) N(x, z)` и выполняет условие точно.

При равном бюджете жёсткая модель даёт относительную L2-ошибку 7.4e-4. Мягкая модель с λ_b=1 даёт 9.5e-2. Это средние по трём seed на шаге 5000. Все таблицы, графики и выводы есть в [отчёте](REPORT.ru.md).

```bash
uv sync
uv run python src/fdm.py
uv run python src/train.py
uv run python src/figures.py
uv run python src/boundary_lift.py
```
