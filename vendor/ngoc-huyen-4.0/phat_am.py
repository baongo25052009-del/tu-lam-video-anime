"""Ngọc Huyền 4.0 Anime Pro — Việt hóa từ vựng anime, tên nhân vật và làm sạch dấu câu chống vấp."""
from collections.abc import Mapping
import re
from unicodedata import normalize

DEFAULT_READINGS = {
    # Kênh & thuật ngữ review
    "Akame Review": "A ka mê ri viu",
    "akame review": "A ka mê ri viu",
    "All In One": "trọn bộ",
    # Firefly Wedding (Hotaru no Yomeiri / Đám Cưới Đom Đóm)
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
    "Meiji": "Mê gi",
    "kimono": "ki mô nô",
    "Kimono": "ki mô nô",
    "obi": "ô bi",
    "katana": "ca ta na",
    "yakuza": "ya cu da",
    "sake": "sa kê",
    "yandere": "cuồng yêu",
    # Chitose Is in the Ramune Bottle (Part 2)
    "Saku": "Xa cu",
    "Chitose": "Chi tô xê",
    "Asuka": "A xu ca",
    "Nishino": "Ni shi nô",
    "Haru": "Ha ru",
    "Aomi": "A ô mi",
    "Yuzuki": "Du du ki",
    "Nanase": "Na na xê",
    "Yuuko": "Du cô",
    "Hiiragi": "Hi i ra gi",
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
    "Fukui": "Phu cu i",
    "Tokyo": "Tô ki ô",
    "Shinjuku": "Shin du cu",
    "Kabukicho": "Ca bu ki chô",
    "Jimbocho": "Gim bô chô",
    "Takadanobaba": "Ta ca đa nô ba ba",
    "Kinokuniya": "Ki nô cu ni ya",
    "Shinkansen": "Shin can xen",
    "Echizen": "Ê chi den",
    "Asuwa": "A xu oa",
    "Ashiwa": "A shi oa",
    "Ramune": "Ra mu nê",
    "Inter-High": "In tơ Hai",
    "Papico": "Pa pi cô",
    "Kura-sensei": "thầy Cu ra",
    "Kura": "Cu ra",
    "Kuranosuke": "Cu ra nô xu kê",
    "Misaki": "Mi xa ki",
    "Nana": "Na na",
    "Umi": "U mi",
    "Team": "nhóm",
    "pijama": "pi da ma",
    "centimet": "xen ti mét",
    "sofa": "xô pha",
    "neon": "nê ông",
    "rock": "rốc",
    "drama": "đờ ra ma",
    "tsundere": "ngoài lạnh trong nóng",
    # Doraemon & kinh điển
    "Doraemon": "Đô rê mon",
    "Nobita": "Nô bi ta",
    "Shizuka": "Shi du ca",
    "Xuka": "Xu ca",
    "Suneo": "Xu nê ô",
    "Jaian": "Chai en",
    "Chaien": "Chai en",
    "Dekisugi": "Đê ki xu gi",
    # Shonen & phổ biến
    "Naruto": "Na ru tô",
    "Sasuke": "Xa xu kê",
    "Sakura": "Sa cu ra",
    "Kakashi": "Ka ka shi",
    "Itachi": "I ta chi",
    "Madara": "Ma đa ra",
    "Luffy": "Lu phi",
    "Zoro": "Dô rô",
    "Sanji": "San di",
    "Nami": "Na mi",
    "Chopper": "Chóp pơ",
    "Shanks": "Xanh",
    "Goku": "Gô ku",
    "Vegeta": "Vê gi ta",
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
    "Mikasa": "Mi ka xa",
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
    # Thuật ngữ anime / manga / isekai / game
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
    "plot twist": "cú lật kèo",
    "flashback": "hồi tưởng",
    "opening": "nhạc mở đầu",
    "ending": "nhạc kết",
    "robot": "rô bốt",
    "mecha": "mê ca",
    "cyborg": "xai bóc",
    # Terror Man (2026) characters & terms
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
    "SWAT": "đặc nhiệm",
    "drone": "máy bay không người lái",
    "YJN": "đài truyền hình",
    "Seoul": "Xơ un",
    "Busan": "Bu xan",
    "mafia": "ma phi a",
    "BB": "bi bi",
}


def sanitize_punctuation(text: str) -> str:
    """Loại bỏ dấu câu dễ gây vấp/khựng âm trong VieNeu v3turbo nhưng giữ nguyên ngữ điệu tự nhiên."""
    s = normalize("NFC", text)
    # Bỏ dấu ngoặc kép gây ngắt hơi gượng
    s = re.sub(r'[""“”«»\'`]', "", s)
    # Gạch ngang dài -> dấu phẩy lấy hơi mượt
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    # 'và...' / 'mà...' -> nối tự nhiên không phẩy gượng; các dấu ba chấm khác -> phẩy mượt
    s = re.sub(r"\b(và|mà|là)\s*(?:\.\.\.|…)\s*", r"\1 ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*(?:\.\.\.|…)\s*", ", ", s)
    # Dấu hỏi chấm than ghép -> dấu hỏi đơn
    s = re.sub(r"[?!]{2,}", "?", s)
    # Hai chấm trước lời thoại -> dấu phẩy nhẹ để không khựng gắt
    s = re.sub(r":\s+", ", ", s)
    # Gộp dấu phẩy / khoảng trắng thừa
    s = re.sub(r",\s*,+", ", ", s)
    s = re.sub(r"\s+([,.;!?])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def prepare_text(text: str, custom_readings: Mapping[str, str] | None = None, *, auto_transliterate: bool = True) -> str:
    if custom_readings is not None:
        if not isinstance(custom_readings, Mapping):
            raise ValueError("Từ điển phải là một đối tượng JSON gồm cách viết và cách đọc.")
        # Accept either a flat {raw: spoken} map OR a full series lexicon dict containing "entries"
        check_map = custom_readings.get("entries") if isinstance(custom_readings.get("entries"), Mapping) else custom_readings
        for raw, spoken in check_map.items():
            if not isinstance(raw, str) or not isinstance(spoken, str) or not raw.strip() or not spoken.strip():
                raise ValueError("Cách viết và cách đọc phải là chuỗi có nội dung.")
    try:
        from pathlib import Path
        import sys
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from pronunciation import prepare_spoken_text

        merged_lex: dict[str, str] = {k: v for k, v in DEFAULT_READINGS.items()}
        if custom_readings is not None:
            src_map = custom_readings.get("entries") if isinstance(custom_readings.get("entries"), Mapping) else custom_readings
            for raw, spoken in src_map.items():
                merged_lex[normalize("NFC", raw.strip())] = normalize("NFC", spoken.strip())
        return prepare_spoken_text(
            text,
            merged_lex,
            auto_transliterate_unknown=auto_transliterate,
            sanitize_punct=True,
        )
    except Exception:
        cleaned = sanitize_punctuation(text)
        readings = {key.casefold(): value for key, value in DEFAULT_READINGS.items()}
        if custom_readings is not None:
            src_map = custom_readings.get("entries") if isinstance(custom_readings.get("entries"), Mapping) else custom_readings
            for raw, spoken in src_map.items():
                readings[normalize("NFC", raw.strip()).casefold()] = normalize("NFC", spoken.strip())
        keys = sorted(readings, key=len, reverse=True)
        pattern = re.compile(r"(?<![0-9A-Za-zÀ-ỹ_])(?:" + "|".join(re.escape(key) for key in keys) + r")(?![0-9A-Za-zÀ-ỹ_])", re.IGNORECASE)
        return pattern.sub(lambda match: readings.get(match.group().casefold(), match.group()), cleaned)
