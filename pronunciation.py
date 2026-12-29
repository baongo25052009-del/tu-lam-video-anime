#!/usr/bin/env python3
"""
Akame Studio — Unified Per-Series Pronunciation Lexicon & Spoken-Form Engine.

Used consistently across:
  1. Primary local voice (Ngọc Huyền 4.0 Anime Pro / VieNeu)
  2. Fallback voice (Edge-TTS Hoài My Neural)
  3. Per-phrase re-synthesis & TTS cache invalidation
  4. Independent ASR verification (comparing Whisper transcript against both display and spoken forms)

Design principles:
  - Display text (`beat["text"]`) ALWAYS remains clean original spelling (e.g., "Yoshina Ageha", "Psyren", "PSI").
  - Spoken text (`beat["spoken_text"]`) applies longest-match, alias-first, Unicode-boundary substitution.
  - Distinguishes proper names (characters/places/organizations) from terms/acronyms.
  - Derives per-series lexicon dynamically from canonical character metadata (AniList full/first/native)
    + storyboard proper nouns + optional per-series user overrides — zero hardcoded anime-specific branching.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PRONUNCIATION_VERSION = 2

# ---------------------------------------------------------------------------
# 1. Curated general terms / acronyms (distinguished from proper names)
# ---------------------------------------------------------------------------
COMMON_TERM_READINGS: dict[str, str] = {
    "Akame Review": "A ca mê ri viu",
    "All In One": "trọn bộ",
    "Inter-High": "In tơ Hai",
    "Love Hotel": "khách sạn tình yêu",
    "plot twist": "cú lật kèo",
    "flashback": "hồi tưởng",
    "opening": "nhạc mở đầu",
    "ending": "nhạc kết",
    "anime": "a ni me",
    "manga": "man ga",
    "manhwa": "man hoa",
    "isekai": "i xê kai",
    "shonen": "sô nen",
    "seinen": "xê nên",
    "otaku": "ô ta cu",
    "waifu": "oai phu",
    "sensei": "xen xê",
    "senpai": "xen pai",
    "kohai": "cô hai",
    "kimono": "ki mô nô",
    "obi": "ô bi",
    "katana": "ca ta na",
    "yakuza": "ya cu da",
    "sake": "sa kê",
    "yandere": "cuồng yêu",
    "tsundere": "ngoài lạnh trong nóng",
    "chakra": "chắc ra",
    "haki": "ha ki",
    "mana": "ma na",
    "titan": "ti tan",
    "demon": "đê môn",
    "boss": "bót",
    "skill": "xờ kiu",
    "level": "le vồ",
    "buff": "búp",
    "nerf": "nớp",
    "combo": "com bô",
    "quest": "quét",
    "guild": "giu",
    "dungeon": "đăn dừn",
    "system": "hệ thống",
    "robot": "rô bốt",
    "mecha": "mê ca",
    "cyborg": "xai bóc",
    "pijama": "pi da ma",
    "centimet": "xen ti mét",
    "sofa": "xô pha",
    "neon": "nê ông",
    "rock": "rốc",
    "drama": "đờ ra ma",
    "mafia": "ma phi a",
    "drone": "máy bay không người lái",
    "SWAT": "đặc nhiệm",
    "Shinkansen": "Shin can xen",
    "Ramune": "Ra mu nê",
    "Papico": "Pa pi cô",
    "Team": "nhóm",
    # Common sci-fi / RPG / esper acronyms (term readings, not character names)
    "PSI": "Pi Ét Ai",
    "RPG": "A Pi Di",
    "NPC": "En Pi Xi",
    "DNA": "Đi En Ây",
    "VIP": "Vi Ai Pi",
    "MVP": "Em Vi Pi",
    "FBI": "Ép Bi Ai",
    "CIA": "Xi Ai Ây",
    "CEO": "Xi I Ô",
    "CPU": "Xi Pi Diu",
    "AI": "Ây Ai",
    "IQ": "Ai Qiu",
    "HP": "Ếch Pi",
    "MP": "Em Pi",
    "EXP": "Ích Pi",
    "TV": "ti vi",
    "MC": "em xi",
    "ID": "ai đi",
    "GPS": "Di Pi Ét",
    "SOS": "Ét Ô Ét",
}

# Curated verified proper-name readings (places + widely recurring names)
CURATED_NAME_READINGS: dict[str, str] = {
    # Japanese / Korean major cities & landmarks
    "Tokyo": "Tô ki ô",
    "Kyoto": "Ki ô tô",
    "Osaka": "Ô xa ca",
    "Shinjuku": "Shin du cu",
    "Shibuya": "Shi bu ya",
    "Shizuoka": "Shi du ô ca",
    "Hokkaido": "Hốc cai đô",
    "Okinawa": "Ô ki na oa",
    "Yokohama": "Yô cô ha ma",
    "Nagoya": "Na gô ya",
    "Kabukicho": "Ca bu ki chô",
    "Jimbocho": "Gim bô chô",
    "Takadanobaba": "Ta ca đa nô ba ba",
    "Kinokuniya": "Ki nô cu ni ya",
    "Fukui": "Phu cu i",
    "Meiji": "Mê gi",
    "Seoul": "Xơ un",
    "Busan": "Bu xan",
    # Well-known classic & recurring anime names (preserved for backward compatibility)
    "Doraemon": "Đô rê mon",
    "Nobita": "Nô bi ta",
    "Shizuka": "Shi du ca",
    "Xuka": "Xu ca",
    "Suneo": "Xu nê ô",
    "Jaian": "Chai en",
    "Chaien": "Chai en",
    "Dekisugi": "Đê ki xu ghi",
    "Naruto": "Na ru tô",
    "Sasuke": "Xa xu kê",
    "Sakura": "Sa cu ra",
    "Kakashi": "Ca ca shi",
    "Itachi": "I ta chi",
    "Madara": "Ma đa ra",
    "Luffy": "Lu phi",
    "Zoro": "Dô rô",
    "Sanji": "San di",
    "Nami": "Na mi",
    "Chopper": "Chóp pơ",
    "Shanks": "Xanh",
    "Goku": "Gô cu",
    "Vegeta": "Vê ghi ta",
    "Frieza": "Phi dê",
    "Tanjiro": "Tan gi rô",
    "Nezuko": "Nê du cô",
    "Zenitsu": "Dê nít xu",
    "Inosuke": "I nô xu kê",
    "Muzan": "Mu dan",
    "Gojo": "Gô dô",
    "Sukuna": "Xu cu na",
    "Itadori": "I ta đô ri",
    "Megumi": "Mê gu mi",
    "Eren": "Ê ren",
    "Mikasa": "Mi ca xa",
    "Levi": "Lê vi",
    "Conan": "Cô nan",
    "Shinichi": "Shi ni chi",
    "Haibara": "Hai ba ra",
    "Frieren": "Phri ren",
    "Fern": "Phơn",
    "Stark": "Xờ tác",
    "Jinwoo": "Din u",
    "Saitama": "Sai ta ma",
    "Genos": "Gê nốt",
    "Anya": "A nha",
    "Loid": "Loi",
    "Denji": "Đen di",
    "Makima": "Ma ki ma",
    "Ichigo": "I chi gô",
    "Aizen": "Ai den",
    "Rimuru": "Ri mu ru",
    "Ainz": "En",
    # Preserved readings from previous studio runs
    "Satoko": "Sa tô cô",
    "Kirigaya": "Ki ri ga ya",
    "Shinpei": "Shin pê",
    "Goto": "Gô tô",
    "Kotaro": "Cô ta rô",
    "Ogawa": "Ô ga oa",
    "Mitsueda": "Mi xu ê đa",
    "Jubei": "Du bê",
    "Miwako": "Mi oa cô",
    "Rie": "Ri ê",
    "Tennyo": "Ten nhô",
    "Isekichi": "I xê ki chi",
    "Eishin": "Ê shin",
    "Nitobe": "Ni tô bê",
    "Tamaki": "Ta ma ki",
    "Yamamoto": "Ya ma mô tô",
    "Yukari": "Du ca ri",
    "Aoi": "A ôi",
    "Hatsune": "Ha xu nê",
    "Sawarabi": "Sa oa ra bi",
    "Shido": "Shi đô",
    "Mizutani": "Mi du ta ni",
    "Ozoe": "Ô dô ê",
    "Saku": "Xa cu",
    "Chitose": "Chi tô xê",
    "Asuka": "A xu ca",
    "Nishino": "Ni shi nô",
    "Haru": "Ha ru",
    "Aomi": "A ô mi",
    "Yuzuki": "Du du ki",
    "Nanase": "Na na xê",
    "Yuuko": "Du cô",
    "Hiiragi": "Hi i ra ghi",
    "Yua": "Du a",
    "Uchida": "U chi đa",
    "Nazuna": "Na du na",
    "Ayase": "A ya xê",
    "Kaito": "Cai tô",
    "Asano": "A xa nô",
    "Kazuki": "Ca du ki",
    "Kenta": "Ken ta",
    "Yamazaki": "Ya ma da ki",
    "Ezaki": "Ê da ki",
    "Wataya": "Oa ta ya",
    "Atomu": "A tô mu",
    "Yusuke": "Du xu kê",
    "Mai Todo": "Mai Tô đô",
    "Todo": "Tô đô",
    "Ashiba": "A shi ba",
    "Ashitaka": "A shi ta ca",
    "Fujishi": "Phu gi shi",
    "Echizen": "Ê chi den",
    "Asuwa": "A xu oa",
    "Ashiwa": "A shi oa",
    "Kura-sensei": "thầy Cu ra",
    "Kura": "Cu ra",
    "Kuranosuke": "Cu ra nô xu kê",
    "Misaki": "Mi xa ki",
    "Nana": "Na na",
    "Umi": "U mi",
    "Min Jung-woo": "Min Dâng u",
    "Jung-woo": "Dâng u",
    "Lilia": "Li li a",
    "Bong-chun": "Bông chun",
    "Kim Bong-chun": "Kim Bông chun",
    "Hyun-seong": "Hiên xơng",
    "Lee Hyun-seong": "Li Hiên xơng",
    "Min-ji": "Min di",
    "Lee Min-ji": "Li Min di",
    "Min-hyuk": "Min húc",
    "Kim Min-hyuk": "Kim Min húc",
    "Jun-woo": "Dun u",
    "Han Jun-woo": "Han Dun u",
    "Deok-man": "Đớc man",
    "Jang Deok-man": "Dang Đớc man",
    "Su-ho": "Xu hô",
    "Jin Su-ho": "Din Xu hô",
    "Jeungdeokgyo": "Dâng đớc ki ô",
    "Gwangan": "Goang an",
    "Yanghwa": "Dang hoa",
    "Daehan": "Đê han",
    "Hapjeong": "Háp dơng",
    "Terror Man": "Te rơ Men",
}

# Pure-ASCII Vietnamese words (no diacritics) that MUST NEVER be mistaken for foreign names
_VI_PLAIN_ASCII_STOPWORDS: frozenset[str] = frozenset({
    "ai", "an", "anh", "ao", "ba", "ban", "bao", "bay", "be", "ben", "bi", "bia", "binh",
    "bo", "boi", "bon", "bong", "buoc", "ca", "cac", "cai", "cam", "can", "cao", "cap",
    "cat", "cau", "cay", "cha", "cham", "chan", "chao", "chap", "chat", "chay", "che",
    "chen", "chet", "chi", "chia", "chiec", "chien", "chieu", "chim", "chin", "cho",
    "choi", "chon", "chong", "chu", "chua", "chuc", "chui", "chung", "chut", "chuyen",
    "co", "coi", "con", "cong", "cu", "cua", "cuc", "cung", "cuoc", "cuoi", "cuop", "cuu",
    "da", "dai", "dam", "dan", "dang", "danh", "dao", "dap", "dat", "dau", "day", "de",
    "dem", "den", "deo", "dep", "di", "dia", "diem", "dien", "dieu", "dinh", "do", "doa",
    "doc", "doi", "don", "dong", "du", "dua", "duc", "dui", "dung", "duoc", "duoi", "duong",
    "em", "ep", "ga", "gai", "gam", "gan", "gang", "gap", "gat", "gau", "gay", "ghe",
    "ghi", "gi", "gia", "giai", "giam", "gian", "giao", "giap", "giat", "giau", "giay",
    "giet", "gio", "gioi", "giong", "giu", "giua", "giup", "go", "goi", "gom", "gon",
    "gong", "gop", "got", "gu", "gui", "guong", "ha", "hai", "ham", "han", "hang", "hanh",
    "hao", "hap", "hat", "hau", "hay", "he", "hen", "het", "hi", "hien", "hieu", "hinh",
    "ho", "hoa", "hoac", "hoai", "hoan", "hoang", "hoc", "hoi", "hom", "hon", "hong",
    "hop", "hot", "hu", "hua", "hung", "huong", "huy", "im", "in", "it", "ke", "kem",
    "ken", "keo", "kep", "ket", "keu", "kha", "khac", "khach", "khai", "kham", "khan",
    "khang", "khanh", "khao", "khap", "khat", "khau", "khe", "khen", "kheo", "khep",
    "khi", "khien", "khinh", "kho", "khoa", "khoac", "khoai", "khoan", "khoang", "khoc",
    "khoe", "khoi", "khong", "khu", "khua", "khuc", "khung", "khuya", "khuyen", "kia",
    "kiem", "kien", "kiet", "kieu", "kim", "kin", "kinh", "kip", "ky", "la", "lac",
    "lai", "lam", "lan", "lang", "lanh", "lao", "lap", "lat", "lau", "lay", "le", "len",
    "leo", "let", "li", "lia", "lich", "lien", "lieu", "linh", "lo", "loa", "loai", "loan",
    "loang", "loc", "loi", "lom", "lon", "long", "lop", "lot", "lu", "lua", "luat", "luc",
    "lui", "lun", "lung", "luoc", "luoi", "luon", "luong", "luot", "lut", "ly", "ma",
    "mac", "mai", "man", "mang", "manh", "mao", "mat", "mau", "may", "me", "mem", "men",
    "meo", "met", "mi", "mia", "mien", "mieng", "minh", "mit", "mo", "moc", "moi", "mom",
    "mon", "mong", "mot", "mu", "mua", "muc", "mui", "mun", "mung", "muoi", "muon", "muot",
    "mut", "my", "na", "nam", "nan", "nang", "nao", "nap", "nat", "nau", "nay", "ne",
    "nem", "nen", "neo", "nep", "net", "neu", "nga", "ngac", "ngai", "ngam", "ngan",
    "ngang", "ngao", "ngap", "ngat", "ngau", "ngay", "nghe", "nghi", "nghia", "nghiem",
    "nghien", "nghiep", "ngo", "ngoa", "ngoai", "ngoan", "ngoc", "ngoi", "ngon", "ngong",
    "ngot", "ngu", "ngua", "nguc", "ngui", "ngung", "nguoc", "nguoi", "nguon", "nguy",
    "nguyen", "nha", "nhac", "nhai", "nham", "nhan", "nhang", "nhanh", "nhao", "nhap",
    "nhat", "nhau", "nhay", "nhe", "nhem", "nhet", "nhi", "nhieu", "nhin", "nhip", "nho",
    "nhoc", "nhom", "nhon", "nhot", "nhu", "nhuc", "nhun", "nhung", "nhuong", "ni", "niem",
    "nin", "niu", "no", "noc", "noi", "nom", "non", "nong", "not", "nu", "nua", "nuc",
    "nui", "nung", "nuoc", "nuoi", "nuot", "nut", "o", "oa", "oai", "oan", "oc", "oi",
    "om", "on", "ong", "op", "ot", "pha", "phac", "phai", "pham", "phan", "phang", "phao",
    "phap", "phat", "phe", "phen", "phep", "phi", "phia", "phien", "phim", "pho", "phoi",
    "phong", "phot", "phu", "phuc", "phun", "phung", "phuoc", "phuong", "phut", "qua",
    "quai", "quan", "quang", "quanh", "quat", "quay", "que", "quen", "quet", "qui", "quoc",
    "quy", "quyen", "quyet", "quyt", "ra", "rac", "rai", "ram", "ran", "rang", "ranh",
    "rao", "rap", "rat", "rau", "ray", "re", "ren", "reo", "ret", "ri", "ria", "rieng",
    "ro", "roc", "roi", "rom", "ron", "rong", "rot", "ru", "rua", "ruc", "rui", "run",
    "rung", "ruoc", "ruoi", "ruot", "ruou", "rut", "sa", "sac", "sai", "sam", "san",
    "sang", "sanh", "sao", "sap", "sat", "sau", "say", "se", "sen", "set", "si", "sieu",
    "sinh", "so", "soa", "soai", "soan", "soat", "soc", "soi", "som", "son", "song", "sot",
    "su", "sua", "suc", "sui", "sum", "sun", "sung", "suoi", "suon", "suong", "suot", "sut",
    "suy", "sy", "ta", "tac", "tai", "tam", "tan", "tang", "tanh", "tao", "tap", "tat",
    "tau", "tay", "te", "tem", "ten", "teo", "tep", "tet", "tha", "thac", "thai", "tham",
    "than", "thang", "thanh", "thao", "thap", "that", "thau", "thay", "the", "them", "then",
    "theo", "thep", "thet", "thi", "thia", "thich", "thien", "thiep", "thiet", "thieu",
    "thinh", "thit", "tho", "thoa", "thoai", "thoang", "thoat", "thoc", "thoi", "thom",
    "thon", "thong", "thot", "thu", "thua", "thuan", "thuat", "thuc", "thue", "thui",
    "thun", "thung", "thuoc", "thuong", "thut", "thuy", "thuyen", "ti", "tia", "tich",
    "tiec", "tiem", "tien", "tieng", "tiep", "tiet", "tieu", "tim", "tin", "tinh", "tip",
    "tit", "to", "toa", "toac", "toan", "toang", "toc", "toi", "tom", "ton", "tong", "tot",
    "tra", "trac", "trai", "tram", "tran", "trang", "tranh", "trao", "trat", "trau", "tray",
    "tre", "tren", "treo", "tret", "tri", "trien", "trieu", "trinh", "tro", "troc", "troi",
    "trom", "tron", "trong", "trot", "tru", "trua", "truc", "trui", "trum", "trung", "truoc",
    "truong", "truot", "trut", "truyen", "tu", "tua", "tuan", "tuc", "tui", "tum", "tun",
    "tung", "tuoc", "tuoi", "tuon", "tuong", "tut", "tuy", "tuyen", "tuyet", "ty", "ua",
    "uc", "ui", "um", "un", "ung", "uoc", "uon", "uong", "uop", "uot", "up", "ut", "uy",
    "va", "vac", "vai", "vam", "van", "vang", "vanh", "vao", "vap", "vat", "vay", "ve",
    "ven", "veo", "vet", "vi", "via", "vich", "vien", "viet", "viec", "vinh", "vit", "vo",
    "voc", "voi", "vom", "von", "vong", "vot", "vu", "vua", "vuc", "vui", "vun", "vung",
    "vuon", "vuong", "vuot", "vut", "vy", "xa", "xac", "xai", "xam", "xan", "xang", "xanh",
    "xao", "xap", "xat", "xau", "xay", "xe", "xem", "xen", "xeo", "xep", "xet", "xi",
    "xia", "xich", "xien", "xiet", "xin", "xinh", "xit", "xo", "xoa", "xoac", "xoai",
    "xoan", "xoang", "xoay", "xoc", "xoi", "xom", "xon", "xong", "xot", "xu", "xua",
    "xuan", "xuat", "xuc", "xui", "xum", "xung", "xuoi", "xuong", "xuot", "xut", "xuyen",
    "y", "yen", "yeu",
})

# Pronounceable English/Western acronyms or all-caps organization names (read as words, not letter-by-letter)
_PRONOUNCEABLE_ALLCAPS: dict[str, str] = {
    "WISE": "Oai xờ",
    "NATO": "Na tô",
    "NASA": "Na xa",
    "AEGIS": "I gít",
    "SWORD": "Xót",
    "SOLAR": "Xô la",
    "NOVA": "Nô va",
    "ZERO": "Dê rô",
    "ALPHA": "An pha",
    "OMEGA": "Ô mê ga",
    "BETA": "Bê ta",
    "GAMMA": "Gam ma",
    "DELTA": "Đen ta",
    "SIGMA": "Xích ma",
    "TITAN": "Ti tan",
    "ATLAS": "Át lát",
    "EDEN": "Ê đen",
    "IRIS": "Ai rít",
    "ARES": "A rét",
    "ZEUS": "Dớt",
    "ORION": "Ô rai ơn",
}

_LETTER_VI: dict[str, str] = {
    "A": "Ây", "B": "Bi", "C": "Xi", "D": "Đi", "E": "I", "F": "Ép", "G": "Di",
    "H": "Ếch", "I": "Ai", "J": "Dây", "K": "Kây", "L": "Eo", "M": "Em", "N": "En",
    "O": "Ô", "P": "Pi", "Q": "Qiu", "R": "A", "S": "Ét", "T": "Ti", "U": "Diu",
    "V": "Vi", "W": "Đắp liu", "X": "Ích", "Y": "Oai", "Z": "Dét",
}

# ---------------------------------------------------------------------------
# 2. Systematic Japanese Katakana & Hepburn Romaji -> Vietnamese Phonetics
#    Critical Vietnamese orthography rules:
#      - Hard /g/ before e, i MUST be written "ghê", "ghi" (NEVER "gê", "gi" which read /z/)!
#      - Hard /k/ before e, i is "kê", "ki"; before a, o, u is "ca", "cô", "cu".
#      - Syllabic n attaches smoothly to the preceding vowel ("Ten", "Shin", "Ken", "San").
# ---------------------------------------------------------------------------
_KATA_DIGRAPHS: dict[str, str] = {
    "キャ": "ki a", "キュ": "kiu", "キョ": "ki ô",
    "ギャ": "ghi a", "ギュ": "ghiu", "ギョ": "ghi ô",
    "シャ": "sa", "シュ": "su", "ショ": "sô", "シェ": "shê",
    "ジャ": "gia", "ジュ": "giu", "ジョ": "giô", "ジェ": "giê",
    "チャ": "cha", "チュ": "chu", "チョ": "chô", "チェ": "chê",
    "ニャ": "nha", "ニュ": "nhu", "ニョ": "nhô",
    "ヒャ": "hi a", "ヒュ": "hiu", "ヒョ": "hi ô",
    "ビャ": "bi a", "ビュ": "biu", "ビョ": "bi ô",
    "ピャ": "pi a", "ピュ": "piu", "ピョ": "pi ô",
    "ミャ": "mi a", "ミュ": "miu", "ミョ": "mi ô",
    "リャ": "ri a", "リュ": "riu", "リョ": "ri ô",
    "ファ": "pha", "フィ": "phi", "フェ": "phê", "フォ": "phô",
    "ヴァ": "va", "ヴィ": "vi", "ヴ": "vu", "ヴェ": "vê", "ヴォ": "vô",
    "ティ": "ti", "ディ": "đi", "トゥ": "tu", "ドゥ": "đu",
    "ウィ": "uy", "ウェ": "uê", "ウォ": "uô",
}

_KATA_MONO: dict[str, str] = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "ê", "オ": "ô",
    "カ": "ca", "キ": "ki", "ク": "cu", "ケ": "kê", "コ": "cô",
    "ガ": "ga", "ギ": "ghi", "グ": "gu", "ゲ": "ghê", "ゴ": "gô",
    "サ": "xa", "シ": "shi", "ス": "xu", "セ": "xê", "ソ": "xô",
    "ザ": "da", "ジ": "gi", "ズ": "du", "ゼ": "dê", "ゾ": "dô",
    "タ": "ta", "チ": "chi", "ツ": "xu", "テ": "tê", "ト": "tô",
    "ダ": "đa", "ヂ": "gi", "ヅ": "du", "デ": "đê", "ド": "đô",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "nê", "ノ": "nô",
    "ハ": "ha", "ヒ": "hi", "フ": "phu", "ヘ": "hê", "ホ": "hô",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "bê", "ボ": "bô",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pê", "ポ": "pô",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "mê", "モ": "mô",
    "ヤ": "ya", "ユ": "du", "ヨ": "yô",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "rê", "ロ": "rô",
    "ワ": "oa", "ヲ": "ô",
}

_ROMAJI_MORAE: dict[str, str] = {
    # 3-letter palatalized / cluster morae
    "kya": "ki a", "kyu": "kiu", "kyo": "ki ô",
    "gya": "ghi a", "gyu": "ghiu", "gyo": "ghi ô",
    "sha": "sa", "shu": "su", "sho": "sô", "she": "shê", "shi": "shi",
    "cha": "cha", "chu": "chu", "cho": "chô", "che": "chê", "chi": "chi",
    "tsa": "xa", "tsi": "xi", "tsu": "xu", "tse": "xê", "tso": "xô",
    "nya": "nha", "nyu": "nhu", "nyo": "nhô",
    "hya": "hi a", "hyu": "hiu", "hyo": "hi ô",
    "bya": "bi a", "byu": "biu", "byo": "bi ô",
    "pya": "pi a", "pyu": "piu", "pyo": "pi ô",
    "mya": "mi a", "myu": "miu", "myo": "mi ô",
    "rya": "ri a", "ryu": "riu", "ryo": "ri ô",
    # 2-letter morae
    "ja": "gia", "ju": "giu", "jo": "giô", "je": "giê", "ji": "gi",
    "ka": "ca", "ki": "ki", "ku": "cu", "ke": "kê", "ko": "cô",
    "ga": "ga", "gi": "ghi", "gu": "gu", "ge": "ghê", "go": "gô",
    "sa": "xa", "si": "shi", "su": "xu", "se": "xê", "so": "xô",
    "za": "da", "zi": "gi", "zu": "du", "ze": "dê", "zo": "dô",
    "ta": "ta", "ti": "ti", "tu": "xu", "te": "tê", "to": "tô",
    "da": "đa", "di": "đi", "du": "đu", "de": "đê", "do": "đô",
    "na": "na", "ni": "ni", "nu": "nu", "ne": "nê", "no": "nô",
    "ha": "ha", "hi": "hi", "hu": "phu", "he": "hê", "ho": "hô",
    "fa": "pha", "fi": "phi", "fu": "phu", "fe": "phê", "fo": "phô",
    "ba": "ba", "bi": "bi", "bu": "bu", "be": "bê", "bo": "bô",
    "pa": "pa", "pi": "pi", "pu": "pu", "pe": "pê", "po": "pô",
    "ma": "ma", "mi": "mi", "mu": "mu", "me": "mê", "mo": "mô",
    "ya": "ya", "yu": "du", "yo": "yô",
    "ra": "ra", "ri": "ri", "ru": "ru", "re": "rê", "ro": "rô",
    "wa": "oa", "wi": "uy", "we": "uê", "wo": "ô",
    "va": "va", "vi": "vi", "vu": "vu", "ve": "vê", "vo": "vô",
    # 1-letter vowels
    "a": "a", "i": "i", "u": "u", "e": "ê", "o": "ô",
}

_KANA_TO_KATA_OFFSET = ord("ア") - ord("あ")


def _title_vi_syllables(syls: list[str], *, capitalize_first: bool = True) -> str:
    clean = [s.strip() for s in syls if s and s.strip()]
    if not clean:
        return ""
    joined = " ".join(clean)
    joined = re.sub(r"\s{2,}", " ", joined).strip()
    if capitalize_first and joined:
        return joined[0].upper() + joined[1:]
    return joined


def _attach_coda(syls: list[str], coda: str) -> None:
    if not syls:
        return
    last = syls[-1]
    parts = last.split()
    tail = parts[-1]
    # Avoid duplicating coda if already closed with consonant
    if tail[-1].casefold() in "aăâeêioôơuưy":
        # In Vietnamese phonetics, closed Japanese -en/-em/-et/-ec/-ep sounds natural as open 'e'
        # (e.g. Ten, Ken, Ren, Sen) rather than 'ên' (which collides with 'tên'/'rên').
        if tail.endswith("ê") and coda in ("n", "m", "t", "c", "p"):
            tail = tail[:-1] + "e"
        elif tail.endswith("Ê") and coda in ("n", "m", "t", "c", "p"):
            tail = tail[:-1] + "E"
        parts[-1] = tail + coda
        syls[-1] = " ".join(parts)


def katakana_to_vi(text: str, *, capitalize_first: bool = True) -> str | None:
    """Convert pure Katakana/Hiragana string (e.g. 'アゲハ', 'サイレン', 'タヴー') into Vietnamese phonetic syllables."""
    raw = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not raw:
        return None
    # Convert hiragana to katakana
    chars: list[str] = []
    for ch in raw:
        if "ぁ" <= ch <= "ん":
            chars.append(chr(ord(ch) + _KANA_TO_KATA_OFFSET))
        else:
            chars.append(ch)
    s = "".join(chars)
    # Must contain mostly kana (allow middle dot ・, ー, spaces)
    cleaned_check = re.sub(r"[・\sー\-]", "", s)
    if not cleaned_check or not all(("ァ" <= c <= "ヶ" or c == "ヴ") for c in cleaned_check):
        return None

    words = [w for w in re.split(r"[・\s\-]+", s) if w]
    out_words: list[str] = []
    for w in words:
        syls: list[str] = []
        i = 0
        n = len(w)
        while i < n:
            ch = w[i]
            if ch == "ー":
                i += 1
                continue
            if ch == "ッ":
                # Geminate stop -> natural coda before t/k/p
                nxt = w[i + 1] if i + 1 < n else ""
                if nxt in "カキクケコ":
                    _attach_coda(syls, "c")
                elif nxt in "タチツテト":
                    _attach_coda(syls, "t")
                elif nxt in "パピプペポ":
                    _attach_coda(syls, "p")
                i += 1
                continue
            if ch == "ン":
                nxt = w[i + 1] if i + 1 < n else ""
                coda = "m" if nxt in "バビブベボパピプペポマミムメモ" else "n"
                if syls:
                    _attach_coda(syls, coda)
                else:
                    syls.append("ưn")
                i += 1
                continue
            if i + 1 < n and w[i : i + 2] in _KATA_DIGRAPHS:
                syls.append(_KATA_DIGRAPHS[w[i : i + 2]])
                i += 2
                continue
            if ch in _KATA_MONO:
                syls.append(_KATA_MONO[ch])
                i += 1
                continue
            return None
        w_vi = _title_vi_syllables(syls, capitalize_first=capitalize_first)
        if w_vi:
            out_words.append(w_vi)
    return " ".join(out_words) if out_words else None


def romaji_to_vi(token: str, *, capitalize_first: bool = True) -> str | None:
    """Parse a single Japanese Romaji word (e.g. 'Ageha', 'Sakurako', 'Hiryu', 'Matsuri', 'Oboro') into Vietnamese phonetics."""
    raw = str(token or "").strip()
    if not raw or not raw.isascii() or not re.fullmatch(r"[A-Za-z'’-]+", raw):
        return None
    if "-" in raw:
        parts = [romaji_to_vi(p, capitalize_first=capitalize_first) for p in raw.split("-") if p]
        return " ".join(p for p in parts if p) if all(parts) else None

    s = raw.replace("'", "").replace("’", "").lower()
    # Reject letters that never occur in native Japanese Romaji (l, q, v, x, c outside ch) -> delegate to western_name_to_vi
    if any(ch in s for ch in ("l", "q", "v", "x")):
        return None
    if re.search(r"c(?!h)", s):
        return None
    syls: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        # Handle geminate consonants (tt, kk, pp, ss, cc)
        if i + 1 < n and s[i] == s[i + 1] and s[i] in "ktpsc":
            if syls:
                coda_map = {"k": "c", "t": "t", "p": "p", "c": "t"}
                if s[i] in coda_map:
                    _attach_coda(syls, coda_map[s[i]])
            i += 1
            continue
        # Handle syllabic 'n' (or 'm' before b/p) when NOT followed by a vowel or 'y'
        if s[i] == "n" and (i + 1 == n or s[i + 1] not in "aeiouy"):
            if syls:
                coda = "m" if (i + 1 < n and s[i + 1] in "bpm") else "n"
                _attach_coda(syls, coda)
            else:
                return None
            i += 1
            continue
        if s[i] == "m" and i + 1 < n and s[i + 1] in "bp":
            if syls:
                _attach_coda(syls, "m")
                i += 1
                continue
            return None

        # Match longest mora (3 -> 2 -> 1)
        matched = False
        for k in (3, 2, 1):
            if i + k <= n and s[i : i + k] in _ROMAJI_MORAE:
                mora = s[i : i + k]
                vi_syl = _ROMAJI_MORAE[mora]
                nxt_i = i + k
                if nxt_i < n:
                    nxt_ch = s[nxt_i]
                    if mora.endswith("o") and nxt_ch in ("u", "o"):
                        nxt_i += 1
                    elif mora.endswith("u") and nxt_ch == "u":
                        nxt_i += 1
                    elif mora.endswith("e") and nxt_ch == "i":
                        nxt_i += 1
                    elif mora.endswith("a") and nxt_ch == "a":
                        nxt_i += 1
                    elif mora.endswith("a") and nxt_ch == "i" and (nxt_i + 1 == n or s[nxt_i + 1] not in "aeiouy"):
                        vi_syl = vi_syl + "i"
                        nxt_i += 1
                    elif mora.endswith("o") and nxt_ch == "i" and (nxt_i + 1 == n or s[nxt_i + 1] not in "aeiouy"):
                        vi_syl = vi_syl[:-1] + "ôi"
                        nxt_i += 1
                syls.append(vi_syl)
                i = nxt_i
                matched = True
                break
        if not matched:
            return None

    if not syls:
        return None
    if syls[0] == "xa" and s.startswith(("saku", "sato", "sawa", "saba", "sada")):
        syls[0] = "sa"
    return _title_vi_syllables(syls, capitalize_first=capitalize_first)


def western_name_to_vi(token: str, *, capitalize_first: bool = True) -> str | None:
    """Fallback phonetic Vietnamese approximation for non-Japanese proper nouns (e.g. Psyren, Elmore, Nemesis, Gula, Melzez, Tavoo)."""
    raw = str(token or "").strip()
    if not raw or not raw.isascii() or not re.fullmatch(r"[A-Za-z'-]+", raw):
        return None
    if "-" in raw:
        parts = [western_name_to_vi(p, capitalize_first=capitalize_first) for p in raw.split("-") if p]
        return " ".join(p for p in parts if p) if parts else None

    low = raw.lower()
    if low in _VI_PLAIN_ASCII_STOPWORDS:
        return None
    if len(raw) == 1 and raw.isupper():
        return _LETTER_VI.get(raw, raw)

    if raw.isupper() and 2 <= len(raw) <= 5:
        if raw in _PRONOUNCEABLE_ALLCAPS:
            return _PRONOUNCEABLE_ALLCAPS[raw]
        return " ".join(_LETTER_VI.get(c, c) for c in raw)

    if low.startswith("psy") and len(low) >= 5:
        tail = low[3:]
        tail_vi = romaji_to_vi(tail, capitalize_first=False) or western_name_to_vi(tail, capitalize_first=False) or tail
        out = f"sai {tail_vi}".strip()
        return out[0].upper() + out[1:] if capitalize_first else out

    s = low
    repl = [
        (r"tion$", "sần"),
        (r"sion$", "sần"),
        (r"more$", "mo"),
        (r"door$", "đoa"),
        (r"eu", "iu"),
        (r"oo", "u"),
        (r"ee", "i"),
        (r"ea", "i"),
        (r"er$", "ơ"),
        (r"ph", "ph"),
        (r"qu", "qu"),
        (r"ck", "c"),
        (r"sh", "s"),
        (r"th", "th"),
        (r"mp$", "m"),
    ]
    for pat, dst in repl:
        s = re.sub(pat, dst, s)
    if len(s) >= 5 and s.endswith("e") and s[-2] not in "aeiouy":
        s = s[:-1]

    chunks = re.findall(r"[^aeiouyăâêôơư]*[aeiouyăâêôơư]+(?:[^aeiouyăâêôơưđ](?![aeiouyăâêôơư]))*", s)
    if not chunks:
        return None
    syls: list[str] = []
    for idx_c, ch in enumerate(chunks):
        c = ch
        is_last = (idx_c == len(chunks) - 1)
        c = re.sub(r"^ge", "ghê", c)
        c = re.sub(r"^gi", "ghi", c)
        c = re.sub(r"^ce", "xê", c)
        c = re.sub(r"^ci", "xi", c)
        c = re.sub(r"^c(?=[aou])", "ca" if c.startswith("ca") else ("cô" if c.startswith("co") else "cu"), c)
        c = re.sub(r"^k(?=[aou])", "c", c)
        c = re.sub(r"^z", "d", c)
        c = re.sub(r"^w", "o", c)
        c = re.sub(r"^s(?=i)", "x", c)
        c = re.sub(r"y$", "i", c) if len(c) >= 2 else c
        c = re.sub(r"e$", "ê", c)
        if not (is_last and raw.lower().endswith("more")):
            c = re.sub(r"o$", "ô", c)
        if c.endswith("is"):
            c = c[:-2] + "ít"
        elif c.endswith("ez"):
            c = c[:-2] + "ết"
        else:
            c = re.sub(r"[dz]$", "t", c)
            c = re.sub(r"s$", "t", c) if len(c) >= 3 and c[-2] in "aeiouêô" else c
        c = re.sub(r"l$", "n", c) if len(c) >= 2 else c
        c = re.sub(r"r$", "", c) if len(c) >= 3 and c[-2] in "aêôio" else c
        if c:
            syls.append(c)
    if not syls:
        return None
    return _title_vi_syllables(syls, capitalize_first=capitalize_first)


def transliterate_proper_name(
    name: str,
    *,
    native_hint: str = "",
    custom_overrides: Mapping[str, str] | None = None,
) -> str:
    """Return verified Vietnamese phonetic reading for a multi-word proper name or single foreign token."""
    clean = " ".join(unicodedata.normalize("NFC", str(name or "")).split()).strip()
    if not clean:
        return ""
    cf = clean.casefold()
    if custom_overrides:
        for k, v in custom_overrides.items():
            if unicodedata.normalize("NFC", str(k or "")).strip().casefold() == cf and str(v or "").strip():
                return unicodedata.normalize("NFC", str(v).strip())
    for table in (CURATED_NAME_READINGS, COMMON_TERM_READINGS):
        for k, v in table.items():
            if k.casefold() == cf:
                return v

    # If AniList native text is pure Katakana, trust official Katakana pronunciation!
    if native_hint:
        kata = katakana_to_vi(native_hint)
        if kata:
            return kata

    # Multi-word name: translate each word independently (checking curated table per word first)
    words = clean.split()
    if len(words) > 1:
        out_parts: list[str] = []
        for w in words:
            w_read = transliterate_proper_name(w, custom_overrides=custom_overrides)
            out_parts.append(w_read or w)
        return " ".join(out_parts)

    # Single word: skip if already contains Vietnamese diacritics or is a plain ASCII Vietnamese word
    if not clean.isascii() or clean.lower() in _VI_PLAIN_ASCII_STOPWORDS:
        return clean

    # Try Japanese Romaji first (exact kana mora match), then Western fallback
    rj = romaji_to_vi(clean, capitalize_first=clean[0].isupper())
    if rj:
        return rj
    wk = western_name_to_vi(clean, capitalize_first=clean[0].isupper())
    return wk or clean


# ---------------------------------------------------------------------------
# 3. Per-Series Pronunciation Lexicon Builder & Applier
# ---------------------------------------------------------------------------
_ALLCAPS_TOKEN_RE = re.compile(r"(?<![0-9A-Za-zÀ-ỹ_])([A-Z]{2,5})(?![0-9A-Za-zÀ-ỹ_])")


def _extract_candidate_names_from_beats(beats: list[dict[str, Any]] | None) -> tuple[list[str], list[str]]:
    """Extract ASCII foreign proper names (multi-word & single) and ALL-CAPS acronyms from narration beats."""
    name_counts: dict[str, int] = {}
    term_counts: dict[str, int] = {}
    for b in beats or []:
        txt = str(b.get("text") or "") if isinstance(b, dict) else str(b or "")
        if not txt.strip():
            continue
        for m in _ALLCAPS_TOKEN_RE.finditer(txt):
            tok = m.group(1)
            if tok.lower() not in _VI_PLAIN_ASCII_STOPWORDS:
                term_counts[tok] = term_counts.get(tok, 0) + 1
        for sent in re.split(r"[.!?,;:()\[\]{}…\n—–]+", txt):
            sent = sent.strip()
            if not sent:
                continue
            words = [w.strip(".,;:!?\"'()[]{}-—") for w in sent.split()]
            i = 0
            while i < len(words):
                w = words[i]
                if not w or not w.isascii():
                    i += 1
                    continue
                is_cap = len(w) >= 2 and w[0].isupper() and any(ch.islower() for ch in w[1:])
                if is_cap and (i > 0 or w.lower() not in _VI_PLAIN_ASCII_STOPWORDS):
                    if i + 1 < len(words):
                        w2 = words[i + 1]
                        is_cap2 = bool(w2) and w2.isascii() and (
                            (len(w2) >= 2 and w2[0].isupper() and any(ch.islower() for ch in w2[1:]))
                            or (len(w2) == 1 and w2.isupper())
                        )
                        if is_cap2 and w2.lower() not in _VI_PLAIN_ASCII_STOPWORDS:
                            pair = f"{w} {w2}"
                            name_counts[pair] = name_counts.get(pair, 0) + 1
                            if w.lower() not in _VI_PLAIN_ASCII_STOPWORDS:
                                name_counts[w] = name_counts.get(w, 0) + 1
                            if len(w2) >= 2 and w2.lower() not in _VI_PLAIN_ASCII_STOPWORDS:
                                name_counts[w2] = name_counts.get(w2, 0) + 1
                            i += 2
                            continue
                    if w.lower() not in _VI_PLAIN_ASCII_STOPWORDS:
                        name_counts[w] = name_counts.get(w, 0) + 1
                i += 1
    names = sorted(name_counts.keys(), key=lambda s: (-len(s), -name_counts[s], s))
    terms = sorted(term_counts.keys(), key=lambda s: (-len(s), -term_counts[s], s))
    return names, terms


def build_series_pronunciation_lexicon(
    *,
    anime_title: str = "",
    anime_info: dict[str, Any] | None = None,
    characters: list[dict[str, Any]] | None = None,
    beats: list[dict[str, Any]] | None = None,
    existing_lexicon: dict[str, Any] | None = None,
    custom_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a unified, deterministic, persisted per-series pronunciation lexicon."""
    names: dict[str, str] = {}
    terms: dict[str, str] = dict(COMMON_TERM_READINGS)
    overrides: dict[str, str] = {}

    if isinstance(existing_lexicon, dict):
        for k, v in (existing_lexicon.get("names") or {}).items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                names[unicodedata.normalize("NFC", k.strip())] = unicodedata.normalize("NFC", v.strip())
        for k, v in (existing_lexicon.get("terms") or {}).items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                terms[unicodedata.normalize("NFC", k.strip())] = unicodedata.normalize("NFC", v.strip())
        for k, v in (existing_lexicon.get("overrides") or {}).items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                overrides[unicodedata.normalize("NFC", k.strip())] = unicodedata.normalize("NFC", v.strip())

    if isinstance(custom_overrides, Mapping):
        for k, v in custom_overrides.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                overrides[unicodedata.normalize("NFC", k.strip())] = unicodedata.normalize("NFC", v.strip())

    seen_names_cf = {k.casefold() for k in names}
    seen_terms_cf = {k.casefold() for k in terms}

    def _register_name(raw_n: str, native_hint: str = "") -> None:
        clean = " ".join(unicodedata.normalize("NFC", str(raw_n or "")).split()).strip(" .,:;!?\"'()[]")
        if not clean or len(clean) < 2 or not clean.isascii():
            return
        if clean.lower() in _VI_PLAIN_ASCII_STOPWORDS:
            return
        cf = clean.casefold()
        if cf in seen_names_cf or cf in seen_terms_cf:
            return
        spoken = transliterate_proper_name(clean, native_hint=native_hint, custom_overrides=overrides)
        if spoken and spoken.casefold() != cf:
            names[clean] = spoken
            seen_names_cf.add(cf)

    title_cands: list[str] = []
    if anime_title:
        title_cands.append(anime_title)
    if isinstance(anime_info, dict):
        for k_al in ("title", "english", "romaji"):
            if isinstance(anime_info.get(k_al), str):
                title_cands.append(anime_info[k_al])
        for al in (anime_info.get("aliases") or []):
            if isinstance(al, str):
                title_cands.append(al)
    for tc in title_cands:
        t_clean = str(tc or "").strip()
        if not t_clean:
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z'-]{2,18}", t_clean) and t_clean.lower() not in _VI_PLAIN_ASCII_STOPWORDS:
            t_norm = t_clean[0].upper() + t_clean[1:].lower()
            _register_name(t_norm)
            if t_clean != t_norm:
                _register_name(t_clean)
        else:
            for tok in re.findall(r"\b[A-Z][a-z]{3,16}\b", t_clean):
                if tok.lower() not in _VI_PLAIN_ASCII_STOPWORDS and tok.lower() not in (
                    "the", "and", "from", "with", "into", "under", "over", "season", "part", "world",
                    "another", "student", "council", "bottle", "wedding", "circle", "knight", "system",
                    "game", "goddess", "zero", "believers", "super", "psychic", "policeman", "blue", "box",
                ):
                    _register_name(tok)

    char_list = list(characters or [])
    if not char_list and isinstance(anime_info, dict) and isinstance(anime_info.get("characters"), list):
        char_list = anime_info["characters"]
    for person in char_list:
        if not isinstance(person, dict):
            continue
        nm = person.get("name") if isinstance(person.get("name"), dict) else {}
        full_n = str(nm.get("full") or person.get("full") or "").strip()
        first_n = str(nm.get("first") or person.get("first") or "").strip()
        native_n = str(nm.get("native") or person.get("native") or "").strip()
        if full_n:
            parts = full_n.split()
            full_kata = katakana_to_vi(native_n) if native_n else None
            _register_name(full_n, native_hint=native_n if full_kata and len(parts) == len(full_kata.split()) else "")
            if len(parts) == 2:
                _register_name(f"{parts[1]} {parts[0]}")
                _register_name(parts[0])
                _register_name(parts[1])
        if first_n:
            _register_name(first_n)

    _EN_SYN_STOP = frozenset({
        "the", "and", "for", "with", "from", "into", "onto", "over", "under", "about", "after", "before",
        "while", "when", "where", "what", "which", "whose", "whom", "that", "this", "these", "those",
        "they", "them", "their", "there", "here", "then", "than", "just", "only", "even", "soon", "also",
        "however", "meanwhile", "suddenly", "during", "through", "without", "against", "between", "among",
        "another", "other", "every", "each", "some", "many", "most", "more", "much", "very", "still",
        "high", "school", "student", "students", "freshman", "senior", "junior", "classmate", "friend",
        "friends", "childhood", "boy", "girl", "man", "woman", "young", "normal", "ordinary", "mysterious",
        "mystery", "secret", "strange", "world", "story", "series", "season", "episode", "chapter", "manga",
        "novel", "anime", "source", "written", "official", "japan", "japanese", "english", "tokyo", "city",
        "town", "village", "street", "home", "house", "room", "door", "gate", "phone", "payphone", "booth",
        "card", "red", "blue", "black", "white", "dark", "light", "one", "two", "three", "first", "second",
        "last", "next", "new", "old", "day", "night", "time", "life", "death", "game", "future", "past",
        "power", "powers", "ability", "abilities", "human", "humans", "monster", "monsters", "battle",
        "fight", "magic", "demon", "god", "goddess", "king", "queen", "prince", "princess", "hero", "knight",
        "guild", "academy", "club", "team", "group", "member", "members", "leader", "captain", "master",
        "teacher", "sister", "brother", "mother", "father", "family", "war", "peace", "truth", "fate",
        "destiny", "dream", "memory", "love", "hope", "fear", "heart", "soul", "mind", "body", "blood",
        "sword", "blade", "shield", "ring", "book", "letter", "key", "forest", "castle", "tower", "shrine",
        "temple", "dungeon", "portal", "dimension", "space", "star", "moon", "sun", "sky", "earth", "fire",
        "water", "wind", "ice", "shadow", "missing", "disappears", "disappeared", "search", "find", "finds",
        "named", "called", "known", "becomes", "enters", "meets", "must", "will", "would", "could", "should",
    })
    if isinstance(anime_info, dict):
        syn_parts = [
            str(anime_info.get(k) or "").strip()
            for k in ("synopsis", "description")
            if isinstance(anime_info.get(k), str) and str(anime_info.get(k) or "").strip()
        ]
        if syn_parts:
            syn_names, syn_terms = _extract_candidate_names_from_beats([{"text": " ".join(syn_parts)}])
            for sn in syn_names:
                toks = sn.split()
                if all(t.lower() not in _EN_SYN_STOP for t in toks):
                    _register_name(sn)
            for st in syn_terms:
                cf = st.casefold()
                if st.lower() in _EN_SYN_STOP or cf in seen_terms_cf or cf in seen_names_cf:
                    continue
                if st.upper() in COMMON_TERM_READINGS:
                    terms[st.upper()] = COMMON_TERM_READINGS[st.upper()]
                    seen_terms_cf.add(cf)
                elif st in _PRONOUNCEABLE_ALLCAPS:
                    names[st] = _PRONOUNCEABLE_ALLCAPS[st]
                    seen_names_cf.add(cf)
                elif 2 <= len(st) <= 5:
                    terms[st] = " ".join(_LETTER_VI.get(ch, ch) for ch in st)
                    seen_terms_cf.add(cf)

    beat_names, beat_terms = _extract_candidate_names_from_beats(beats)
    for bn in beat_names:
        _register_name(bn)
    for bt in beat_terms:
        cf = bt.casefold()
        if cf in seen_terms_cf or cf in seen_names_cf:
            continue
        if bt in _PRONOUNCEABLE_ALLCAPS:
            names[bt] = _PRONOUNCEABLE_ALLCAPS[bt]
            seen_names_cf.add(cf)
        elif 2 <= len(bt) <= 5:
            terms[bt] = " ".join(_LETTER_VI.get(ch, ch) for ch in bt)
            seen_terms_cf.add(cf)

    entries: dict[str, str] = {}
    for src_map in (CURATED_NAME_READINGS, COMMON_TERM_READINGS, terms, names, overrides):
        for k, v in src_map.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                entries[unicodedata.normalize("NFC", k.strip())] = unicodedata.normalize("NFC", v.strip())

    dedup_cf: dict[str, tuple[str, str]] = {}
    for k, v in entries.items():
        dedup_cf[k.casefold()] = (k, v)
    final_entries = {k: v for k, v in sorted(dedup_cf.values(), key=lambda kv: (-len(kv[0]), kv[0]))}

    sig_payload = json.dumps(
        {"v": PRONUNCIATION_VERSION, "names": names, "terms": terms, "overrides": overrides},
        ensure_ascii=False,
        sort_keys=True,
    )
    sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]
    return {
        "version": PRONUNCIATION_VERSION,
        "anime_title": anime_title,
        "names": dict(sorted(names.items(), key=lambda kv: (-len(kv[0]), kv[0]))),
        "terms": dict(sorted(terms.items(), key=lambda kv: (-len(kv[0]), kv[0]))),
        "overrides": dict(sorted(overrides.items(), key=lambda kv: (-len(kv[0]), kv[0]))),
        "entries": final_entries,
        "signature": sig,
    }


def _lexicon_to_entries(lexicon: Mapping[str, Any] | None) -> dict[str, str]:
    """Accept either a full lexicon object (from build_series_pronunciation_lexicon) or a flat {raw: spoken} map."""
    merged: dict[str, str] = {}
    for src in (CURATED_NAME_READINGS, COMMON_TERM_READINGS):
        for k, v in src.items():
            merged[unicodedata.normalize("NFC", k).casefold()] = unicodedata.normalize("NFC", v)
    if not isinstance(lexicon, Mapping):
        return merged
    if "entries" in lexicon and isinstance(lexicon["entries"], Mapping):
        for k, v in lexicon["entries"].items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                merged[unicodedata.normalize("NFC", k.strip()).casefold()] = unicodedata.normalize("NFC", v.strip())
    else:
        for k, v in lexicon.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                merged[unicodedata.normalize("NFC", k.strip()).casefold()] = unicodedata.normalize("NFC", v.strip())
    return merged


def sanitize_spoken_punctuation(text: str) -> str:
    """Clean punctuation that causes TTS stutters while preserving natural Vietnamese phrasing pauses."""
    s = unicodedata.normalize("NFC", str(text or ""))
    s = re.sub(r'[""“”«»\'`]', "", s)
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    s = re.sub(r"\b(và|mà|là)\s*(?:\.\.\.|…)\s*", r"\1 ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*(?:\.\.\.|…)\s*", ", ", s)
    s = re.sub(r"[?!]{2,}", "?", s)
    s = re.sub(r":\s+", ", ", s)
    s = re.sub(r",\s*,+", ", ", s)
    s = re.sub(r"\s+([,.;!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def prepare_spoken_text(
    text: str,
    lexicon: Mapping[str, Any] | None = None,
    *,
    auto_transliterate_unknown: bool = True,
    sanitize_punct: bool = True,
) -> str:
    """Transform display Vietnamese narration into natural spoken phonetic text in a SINGLE pass.

    - Preserves display text untouched elsewhere; returns spoken form for TTS & ASR.
    - Longest-match, alias-first substitution with Unicode-safe word boundaries.
    - Never re-transliterates Vietnamese syllables already produced by the lexicon.
    """
    out = sanitize_spoken_punctuation(text) if sanitize_punct else unicodedata.normalize("NFC", str(text or "")).strip()
    if not out:
        return ""
    readings = _lexicon_to_entries(lexicon)
    keys = sorted(readings.keys(), key=len, reverse=True) if readings else []

    if auto_transliterate_unknown:
        lex_alt = "|".join(re.escape(k) for k in keys)
        unknown_alt = r"[A-Z][A-Za-z'-]{1,20}"
        combined = (
            rf"(?<![0-9A-Za-zÀ-ỹ_])(?:(?P<lex>{lex_alt})|(?P<unk>{unknown_alt}))(?![0-9A-Za-zÀ-ỹ_])"
            if lex_alt
            else rf"(?<![0-9A-Za-zÀ-ỹ_])(?P<unk>{unknown_alt})(?![0-9A-Za-zÀ-ỹ_])"
        )

        def _repl_combined(m: re.Match[str]) -> str:
            if lex_alt and m.group("lex") is not None:
                return readings.get(m.group("lex").casefold(), m.group("lex"))
            tok = m.group("unk") or m.group(0)
            if not tok.isascii() or tok.lower() in _VI_PLAIN_ASCII_STOPWORDS:
                return tok
            if not (tok[0].isupper() and (any(c.islower() for c in tok[1:]) or (tok.isupper() and 2 <= len(tok) <= 5))):
                return tok
            tr = transliterate_proper_name(tok)
            return tr if tr else tok

        out = re.sub(combined, _repl_combined, out, flags=re.IGNORECASE)
    elif keys:
        pat = re.compile(
            r"(?<![0-9A-Za-zÀ-ỹ_])(?:" + "|".join(re.escape(k) for k in keys) + r")(?![0-9A-Za-zÀ-ỹ_])",
            re.IGNORECASE,
        )
        out = pat.sub(lambda m: readings.get(m.group(0).casefold(), m.group(0)), out)

    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def extract_atomic_spoken_spans(lexicon: Mapping[str, Any] | None) -> list[str]:
    """Return multi-word spoken name pronunciations that chunkers MUST NEVER split mid-name."""
    spans: set[str] = set()
    if isinstance(lexicon, Mapping):
        for bucket_key in ("names", "overrides", "entries"):
            bucket = lexicon.get(bucket_key)
            if isinstance(bucket, Mapping):
                for val in bucket.values():
                    if isinstance(val, str) and " " in val.strip():
                        spans.add(unicodedata.normalize("NFC", val.strip()))
    return sorted(spans, key=len, reverse=True)


def save_series_lexicon(path: Path, lexicon: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(lexicon, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_series_lexicon(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}
