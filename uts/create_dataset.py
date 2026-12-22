#!/usr/bin/env python3
"""
Generate synthetic but realistic Indonesian online transportation complaint dataset
for multi-class classification of complaint types.
Categories based on common findings in literature: Driver, Aplikasi, Pembayaran, Order, Promo, Lainnya
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# Templates per category (realistic Indonesian complaints)
templates = {
    "Driver": [
        "driver nya kasar banget, bilang-bilang aneh pas di jalan",
        "driver cancel orderan terus padahal udah nunggu lama",
        "driver minta tip padahal tarif sudah sesuai aplikasi",
        "driver nyasar terus, gak ngerti jalan sama sekali",
        "driver merokok di dalam mobil, bau banget",
        "driver ugal-ugalan, ngebut di jalanan sempit",
        "driver bilang location salah terus padahal udah bener",
        "driver chat kasar, gak sopan sama penumpang",
        "driver minta dibayar cash padahal pilih gopay",
        "driver datang telat banget, lebih dari 20 menit",
        "driver motornya kotor dan bau, gak nyaman",
        "driver tiba-tiba cancel tanpa alasan yang jelas",
        "driver ngegas terus, bikin deg-degan",
        "driver gak pakai masker dan kurang ramah",
        "driver minta alamat lengkap padahal sudah di maps",
        "driver ngomel-ngomel karena macet",
        "driver salah alamat drop off, bikin bingung",
        "driver bilang orderan sepi jadi minta naik tarif",
        "driver motornya rusak, banyak getar",
        "driver gak bisa bahasa Indonesia dengan baik",
    ],
    "Aplikasi": [
        "aplikasi error terus pas mau order, loading lama",
        "aplikasi sering crash di hp saya, frustasi",
        "maps di aplikasi gak akurat, lokasi driver salah",
        "aplikasi update malah makin lemot",
        "notifikasi order gak masuk, ketinggalan",
        "aplikasi force close terus saat pembayaran",
        "fitur chat di aplikasi sering error",
        "aplikasi gak bisa login, minta verifikasi terus",
        "gps di aplikasi berantakan, driver susah cari",
        "aplikasi hang saat pilih metode bayar",
        "bug di aplikasi, orderan dobel terus",
        "aplikasi lambat banget loading driver",
        "versi terbaru aplikasi malah banyak error",
        "aplikasi gak bisa refresh lokasi",
        "error 500 di aplikasi pas checkout",
        "aplikasi makan baterai banyak banget",
        "fitur promo di aplikasi gak bisa diklik",
        "aplikasi keluar sendiri tanpa alasan",
        "tampilan aplikasi berantakan di hp saya",
        "aplikasi gak support bahasa Indonesia dengan baik",
    ],
    "Pembayaran": [
        "saldo gopay terpotong dua kali, minta refund",
        "pembayaran gagal terus padahal saldo cukup",
        "tagihan lebih mahal dari yang tertera di aplikasi",
        "voucher gak bisa dipakai padahal masih valid",
        "pembayaran cash ditolak driver, harus transfer",
        "refund lama banget, udah seminggu belum masuk",
        "metode pembayaran error, coba berkali-kali gagal",
        "biaya admin aneh muncul tiba-tiba",
        "gopay saya di-hold tanpa pemberitahuan",
        "pembayaran double charge, minta bantuan cs",
        "kode promo gak terapply di pembayaran",
        "saldo ovo gak terdeteksi di aplikasi",
        "pembayaran qris gagal terus",
        "ada biaya tambahan yang gak dijelaskan",
        "refund ke rekening lama prosesnya",
        "pembayaran dengan kartu kredit error",
        "saldo terpotong tapi orderan gak jalan",
        "sistem pembayaran sering down",
        "invoice gak sesuai dengan yang dibayar",
        "pembayaran cashless sering bermasalah",
    ],
    "Order": [
        "orderan cancel otomatis terus, gak ada driver",
        "lama banget dapet driver, nunggu 30 menit",
        "orderan hilang di sistem, gak ada konfirmasi",
        "status order stuck di mencari driver",
        "order dibatalkan sistem tanpa alasan",
        "gak bisa order karena error lokasi",
        "orderan dobel, dua driver datang",
        "estimasi waktu order gak akurat sama sekali",
        "order cancel tapi saldo tetap terpotong",
        "gak ada driver di area saya padahal jam sepi",
        "order food lama banget sampai",
        "status tracking order gak update",
        "order dibatalkan driver setelah lama nunggu",
        "minimal order gak jelas, tiba-tiba naik",
        "order gak bisa diubah alamat drop",
        "sistem order sering error di jam peak",
        "orderan masuk tapi driver gak datang",
        "gagal order karena koneksi aplikasi",
        "order history hilang di aplikasi",
        "batasan order harian gak transparan",
    ],
    "Promo": [
        "promo gak bisa dipakai padahal syarat terpenuhi",
        "kode promo expired padahal baru didapat",
        "diskon promo gak terapply di total bayar",
        "promo minimal order terlalu tinggi",
        "voucher gratis ongkir gak berfungsi",
        "promo cashback gak masuk ke saldo",
        "syarat promo ribet banget, susah dipenuhi",
        "promo hanya untuk user baru, lama jadi gak dapat",
        "kode referral gak valid terus",
        "promo flash sale habis dalam hitungan detik",
        "diskon 50% gak muncul di aplikasi",
        "promo area terbatas, gak cover lokasi saya",
        "voucher hangus tanpa pemberitahuan",
        "promo stack gak bisa digabung",
        "cashback promo lama cairnya",
        "kode promo case sensitive, ribet",
        "promo gak berlaku untuk metode bayar tertentu",
        "notifikasi promo spam terus",
        "promo yang diiklankan beda dengan realita",
        "batas pemakaian promo terlalu ketat",
    ],
    "Lainnya": [
        "cs lambat merespon keluhan saya",
        "pelayanan customer service kurang memuaskan",
        "keamanan data pribadi kurang dijaga",
        "ada iklan terlalu banyak di aplikasi",
        "fitur baru malah bikin ribet",
        "kebijakan perusahaan kurang jelas",
        "ada perubahan tarif mendadak",
        "layanan di daerah saya kurang bagus",
        "komplain lewat app gak ditanggapi",
        "ada bug di fitur chat cs",
        "pengalaman overall kurang nyaman",
        "saran untuk perbaikan sistem",
        "ada isu privasi yang mengkhawatirkan",
        "update kebijakan privacy memberatkan",
        "fitur loyalty point kurang menarik",
        "ada gangguan server sering",
        "dokumentasi bantuan kurang lengkap",
        "proses verifikasi akun lama",
        "ada fitur yang dijanjikan tapi belum ada",
        "overall service quality menurun",
    ],
}

# Additional variations / slang
prefixes = ["", "hai ", "tolong ", "mohon ", "kenapa ", "lagi ", "udah ", "baru aja ", "hari ini ", "barusan "]
suffixes = ["", " dong", " ya", " banget", " nih", " pls", " tolong dibantu", " kapan dibenerin", " frustasi banget", " kecewa"]

def generate_complaint(category):
    base = random.choice(templates[category])
    prefix = random.choice(prefixes)
    suffix = random.choice(suffixes)
    text = (prefix + base + suffix).strip()
    # occasional typos / informal
    if random.random() < 0.3:
        text = text.replace("aplikasi", "apliksi").replace("driver", "drivernya").replace("gak", "ga")
    if random.random() < 0.2:
        text = text.replace("banget", "bgt").replace("tolong", "tlg")
    return text

# Generate dataset
n_per_class = 150  # balanced ~900 samples
data = []
start_date = datetime(2024, 1, 1)

for cat in templates.keys():
    for i in range(n_per_class):
        text = generate_complaint(cat)
        rating = random.choice([1, 1, 1, 2, 2, 3])  # mostly low for complaints
        date = start_date + timedelta(days=random.randint(0, 600))
        app = random.choice(["Gojek", "Grab", "Maxim"])
        data.append({
            "id": f"{cat[:3].upper()}{i:04d}",
            "teks": text,
            "label": cat,
            "rating": rating,
            "aplikasi": app,
            "tanggal": date.strftime("%Y-%m-%d"),
            "panjang_karakter": len(text),
        })

df = pd.DataFrame(data)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Add a few empty / short for quality check simulation (will be cleaned later)
# but keep clean for main

print(df["label"].value_counts())
print(df.shape)
print(df.head(10))

df.to_csv("/home/workdir/artifacts/project_uts_nlp/data/keluhan_transportasi_online.csv", index=False, encoding="utf-8")
print("Saved dataset.")
