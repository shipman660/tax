
import os
import sys
import traceback

import joblib
import pandas as pd
from PyQt6 import QtCore, QtGui, QtWidgets

from features import clean_and_engineer


APP_TITLE = "Калькулятор стоимости такси (ML)"
DEFAULT_MODEL_PATH = os.path.join("models", "model.joblib")


def as_float(text: str):
    try:
        return float(str(text).replace(",", ".").strip())
    except Exception:
        return None


def as_int(text: str):
    try:
        return int(str(text).strip())
    except Exception:
        return None


class TaxiFareWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.setMinimumSize(1080, 680)

        self.model_pack = None
        self.model = None
        self.best_model = None
        self.target = "fare_amount"
        self.cat_cols = []
        self.num_cols = []

        self.init_ui()
        self.apply_style()
        self.load_model(DEFAULT_MODEL_PATH)

    # ---------- UI ----------
    def init_ui(self):
        central = QtWidgets.QWidget()
        central.setObjectName("Main")
        self.setCentralWidget(central)

        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(18)

        # левый блок (форма)
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(18)

        header = QtWidgets.QFrame()
        header.setObjectName("Header")
        h = QtWidgets.QHBoxLayout(header)
        h.setContentsMargins(22, 16, 22, 16)
        h.setSpacing(12)

        title = QtWidgets.QLabel("Калькулятор стоимости поездки")
        title.setObjectName("HeaderTitle")
        h.addWidget(title)
        h.addStretch(1)

        self.model_chip = QtWidgets.QLabel("Модель: не загружена")
        self.model_chip.setObjectName("StatusChip")
        h.addWidget(self.model_chip)

        left.addWidget(header)

        form_card = QtWidgets.QFrame()
        form_card.setObjectName("Card")
        fc = QtWidgets.QVBoxLayout(form_card)
        fc.setContentsMargins(22, 22, 22, 22)
        fc.setSpacing(14)

        form_title = QtWidgets.QLabel("Введите параметры поездки")
        form_title.setObjectName("CardTitle")
        fc.addWidget(form_title)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 4)
        grid.setColumnMinimumWidth(0, 320)

        row = 0

        # pickup_datetime
        grid.addWidget(self._lbl("Дата и время начала (pickup_datetime)"), row, 0)
        self.dt_input = QtWidgets.QLineEdit()
        self.dt_input.setPlaceholderText("например: 2017-06-01 18:20:00")
        self.dt_input.setText("2017-06-01 18:20:00")
        grid.addWidget(self.dt_input, row, 1)
        row += 1

        # distance
        grid.addWidget(self._lbl("Расстояние (trip_distance)"), row, 0)
        self.dist_input = QtWidgets.QLineEdit()
        self.dist_input.setPlaceholderText("например: 3.2 (обычно мили)")
        self.dist_input.setText("3.2")
        grid.addWidget(self.dist_input, row, 1)
        row += 1

        # passengers
        grid.addWidget(self._lbl("Пассажиры (passenger_count)"), row, 0)
        self.pass_input = QtWidgets.QLineEdit()
        self.pass_input.setPlaceholderText("1..6")
        self.pass_input.setText("1")
        grid.addWidget(self.pass_input, row, 1)
        row += 1

        # optional categorical fields
        sep = QtWidgets.QLabel("Дополнительные параметры (необязательно)")
        sep.setObjectName("SectionTitle")
        fc.addWidget(sep)

        grid2 = QtWidgets.QGridLayout()
        grid2.setHorizontalSpacing(12)
        grid2.setVerticalSpacing(8)
        grid2.setColumnStretch(0, 3)
        grid2.setColumnStretch(1, 4)
        grid2.setColumnMinimumWidth(0, 320)

        r2 = 0
        grid2.addWidget(self._lbl("Поставщик (VendorID)"), r2, 0)
        self.vendor_input = QtWidgets.QLineEdit()
        self.vendor_input.setText("2")
        grid2.addWidget(self.vendor_input, r2, 1)
        r2 += 1

        grid2.addWidget(self._lbl("Тариф (RatecodeID)"), r2, 0)
        self.rate_input = QtWidgets.QLineEdit()
        self.rate_input.setText("1")
        grid2.addWidget(self.rate_input, r2, 1)
        r2 += 1

        grid2.addWidget(self._lbl("Зона посадки (PULocationID)"), r2, 0)
        self.pu_input = QtWidgets.QLineEdit()
        self.pu_input.setPlaceholderText("например: 142")
        grid2.addWidget(self.pu_input, r2, 1)
        r2 += 1

        grid2.addWidget(self._lbl("Зона высадки (DOLocationID)"), r2, 0)
        self.do_input = QtWidgets.QLineEdit()
        self.do_input.setPlaceholderText("например: 236")
        grid2.addWidget(self.do_input, r2, 1)
        r2 += 1

        grid2.addWidget(self._lbl("Тип оплаты (payment_type)"), r2, 0)
        self.pay_input = QtWidgets.QLineEdit()
        self.pay_input.setText("1")
        grid2.addWidget(self.pay_input, r2, 1)
        r2 += 1

        grid2.addWidget(self._lbl("Запись и пересылка (Y/N)"), r2, 0)
        self.store_input = QtWidgets.QLineEdit()
        self.store_input.setText("N")
        grid2.addWidget(self.store_input, r2, 1)
        r2 += 1

        fc.addLayout(grid)
        fc.addSpacing(6)
        fc.addLayout(grid2)

        # buttons
        btn_row = QtWidgets.QHBoxLayout()
        self.calc_btn = QtWidgets.QPushButton("Рассчитать стоимость")
        self.calc_btn.setObjectName("PrimaryButton")
        self.calc_btn.clicked.connect(self.on_calculate)
        btn_row.addWidget(self.calc_btn)

        self.load_btn = QtWidgets.QPushButton("Загрузить другую модель...")
        self.load_btn.clicked.connect(self.on_pick_model)
        btn_row.addWidget(self.load_btn)

        btn_row.addStretch(1)
        fc.addSpacing(10)
        fc.addLayout(btn_row)

        # messages
        self.msg = QtWidgets.QLabel("Готово. Введите данные и нажмите «Рассчитать стоимость».")
        self.msg.setObjectName("MutedText")
        self.msg.setWordWrap(True)
        fc.addWidget(self.msg)

        left.addWidget(form_card, 1)

        root.addLayout(left, 2)

        # правый блок (результат)
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(18)

        result_card = QtWidgets.QFrame()
        result_card.setObjectName("Card")
        rc = QtWidgets.QVBoxLayout(result_card)
        rc.setContentsMargins(22, 22, 22, 22)
        rc.setSpacing(14)

        res_title = QtWidgets.QLabel("Результат")
        res_title.setObjectName("CardTitle")
        rc.addWidget(res_title)

        self.price_label = QtWidgets.QLabel("—")
        self.price_label.setObjectName("BigPrice")
        rc.addWidget(self.price_label)

        hint = QtWidgets.QLabel(
            "Это прогноз модели по данным обучения. В реальном сервисе цена может отличаться из-за тарифов, пробок и коэффициентов."
        )
        hint.setObjectName("MutedText")
        hint.setWordWrap(True)
        rc.addWidget(hint)

        right.addWidget(result_card)

        log_card = QtWidgets.QFrame()
        log_card.setObjectName("Card")
        lc = QtWidgets.QVBoxLayout(log_card)
        lc.setContentsMargins(22, 22, 22, 22)
        lc.setSpacing(10)

        log_title = QtWidgets.QLabel("Диагностика")
        log_title.setObjectName("CardTitle")
        lc.addWidget(log_title)

        self.debug_box = QtWidgets.QPlainTextEdit()
        self.debug_box.setReadOnly(True)
        self.debug_box.setObjectName("LogBox")
        self.debug_box.setPlaceholderText("Здесь будут сообщения и ошибки.")
        lc.addWidget(self.debug_box, 1)

        right.addWidget(log_card, 1)

        root.addLayout(right, 1)

    def _lbl(self, text: str):
        lbl = QtWidgets.QLabel(text)
        lbl.setObjectName("FieldLabel")
        lbl.setWordWrap(True)
        lbl.setMinimumWidth(320)
        lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        return lbl

    # ---------- Style ----------
    def apply_style(self):
        font = QtGui.QFont("Bahnschrift", 11)
        app = QtWidgets.QApplication.instance()
        if app:
            app.setFont(font)

        self.setStyleSheet(
            """
            QWidget#Main {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #0a0a0a, stop:1 #151515);
            }
            QFrame#Header {
                background-color: #0f0f0f;
                border: 1px solid #2a2a2a;
                border-radius: 18px;
            }
            QFrame#Card {
                background-color: #0f0f0f;
                border: 1px solid #2a2a2a;
                border-radius: 18px;
            }
            QLabel#HeaderTitle {
                font-size: 20px;
                font-weight: 700;
                color: #f5f5f5;
            }
            QLabel#StatusChip {
                padding: 6px 14px;
                border-radius: 999px;
                background-color: #0f0f0f;
                border: 1px solid #2a2a2a;
                color: #f7b500;
                font-weight: 700;
            }
            QLabel#CardTitle {
                font-size: 15px;
                font-weight: 700;
                color: #f5f5f5;
            }
            QLabel#SectionTitle {
                color: #f7b500;
                font-size: 12px;
                text-transform: uppercase;
                letter-spacing: 1px;
                font-weight: 700;
            }
            QLabel#FieldLabel {
                color: #f8f8f8;
                font-weight: 600;
                padding-right: 8px;
            }
            QLabel#MutedText {
                color: #c0c0c0;
            }
            QLabel#BigPrice {
                font-size: 42px;
                font-weight: 800;
                color: #f7b500;
                padding: 6px 0;
            }
            QLineEdit {
                min-height: 22px;
                padding: 4px 8px;
                border-radius: 8px;
                border: 1px solid #3a3a3a;
                background-color: #1a1a1a;
                color: #ffffff;
                font-size: 11px;
                font-weight: 600;
            }
            QLineEdit:focus {
                border: 1px solid #f7b500;
            }
            QPushButton {
                min-height: 34px;
                padding: 8px 16px;
                border-radius: 12px;
                border: 1px solid #2f2f2f;
                background-color: #1a1a1a;
                color: #f5f5f5;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #232323;
            }
            QPushButton#PrimaryButton {
                background-color: #f7b500;
                border: none;
                color: #0b0b0b;
                font-weight: 800;
            }
            QPlainTextEdit#LogBox {
                border-radius: 12px;
                border: 1px solid #2f2f2f;
                background-color: #0c0c0c;
                color: #f0f0f0;
                padding: 10px;
                selection-background-color: #f7b500;
                selection-color: #0b0b0b;
            }
            """
        )

    # ---------- Model ----------
    def load_model(self, path: str):
        try:
            pack = joblib.load(path)
            self.model_pack = pack
            self.model = pack["model"]
            self.best_model = pack.get("best_model", "CatBoost")
            self.target = pack.get("target", "fare_amount")
            self.cat_cols = pack.get("cat_cols", [])
            self.num_cols = pack.get("num_cols", [])
            self.model_chip.setText(f"Модель: {self.best_model}")
            self.log(f"Загружена модель: {path}")
        except Exception as e:
            self.model_pack = None
            self.model = None
            self.best_model = None
            self.model_chip.setText("Модель: не загружена")
            self.log("Не удалось загрузить модель.")
            self.log(str(e))

    # ---------- Helpers ----------
    def log(self, text: str):
        self.debug_box.appendPlainText(text)

    def show_error(self, msg: str):
        self.msg.setText(msg)
        self.msg.setStyleSheet("color: #f87171;")

    def show_ok(self, msg: str):
        self.msg.setText(msg)
        self.msg.setStyleSheet("color: #94a3b8;")

    def on_pick_model(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Выберите model.joblib", "", "Joblib (*.joblib);;Все файлы (*.*)"
        )
        if path:
            self.load_model(path)

    def validate_inputs(self):
        # обязательные
        dt = self.dt_input.text().strip()
        if not dt:
            return None, "Укажите дату и время начала поездки (pickup_datetime)."

        dist = as_float(self.dist_input.text())
        if dist is None or dist <= 0:
            return None, "Расстояние должно быть числом > 0 (trip_distance)."


        # пассажиры
        passengers = as_int(self.pass_input.text())
        if passengers is None or passengers <= 0:
            return None, "Пассажиры должны быть целым числом (обычно 1..6)."

        # соберём строку
        row = {
            "pickup_datetime": dt,
            "trip_distance": dist,
            "passenger_count": passengers,

            # опциональные
            "VendorID": self.vendor_input.text().strip() or "2",
            "RatecodeID": self.rate_input.text().strip() or "1",
            "payment_type": self.pay_input.text().strip() or "1",
            "store_and_fwd_flag": (self.store_input.text().strip() or "N").upper(),
            "PULocationID": self.pu_input.text().strip() or "NA",
            "DOLocationID": self.do_input.text().strip() or "NA",
        }
        return row, None

    # ---------- Action ----------
    def on_calculate(self):
        if self.model is None:
            self.show_error("Сначала обучи модель и проверь, что существует models/model.joblib.")
            return

        row, err = self.validate_inputs()
        if err:
            self.show_error(err)
            return

        try:
            self.show_ok("Считаю прогноз...")

            df = pd.DataFrame([row])

            # те же преобразования, что при обучении
            df_fe = clean_and_engineer(df, target=self.target)

            if df_fe is None or len(df_fe) == 0:
                self.show_error("Эта поездка не прошла очистку (clean_and_engineer выкинул строку). Проверь значения.")
                return

            # таргета нет, но на всякий случай
            if self.target in df_fe.columns:
                X = df_fe.drop(columns=[self.target])
            else:
                X = df_fe

            if self.best_model == "CatBoost":
                model_cols = list(self.cat_cols + self.num_cols)
                for c in model_cols:
                    if c not in X.columns:
                        X[c] = "NA" if c in self.cat_cols else pd.NA
                X_used = X[model_cols].copy()

                # CatBoost: категории строками
                for c in self.cat_cols:
                    if c in X_used.columns:
                        X_used[c] = X_used[c].astype("string").fillna("NA")

                pred = float(self.model.predict(X_used)[0])
            else:
                pred = float(self.model.predict(X)[0])

            self.price_label.setText(f"{pred:.2f}")
            self.show_ok("Готово ✅")
            self.log("OK: предсказание рассчитано.")
            self.log(f"Вход: {row}")
            self.log(f"Прогноз: {pred:.6f}")

        except Exception as e:
            self.show_error("Ошибка при расчёте. См. «Диагностика».")
            self.log("ERROR:")
            self.log(str(e))
            self.log(traceback.format_exc())


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = TaxiFareWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
