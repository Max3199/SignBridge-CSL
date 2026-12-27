"""
双向手语翻译（Reverse SLT）模块：自然汉语文本 / 语音转文字 -> 中国手语 Gloss 序列与 3D 骨架动画指令。

核心能力：
1. 最长优先词典匹配（支持全部 200 核心词 + 26 汉语指拼字母 + 动态加载用户自定义手势）；
2. 130+ 高频汉语口语同义词与数字映射（如 洗手间→厕所、买单→结账、打车→出租车、0~9→零~九）；
3. 汉语 SVO -> CSL 手语语序规整（过滤无实义虚词「的/了/吗/呢/吧/啊/很/坐/喝/带」等）；
4. 英文/拼音字母自动路由至 26 字母汉语指拼分支，返回每词完整元数据与覆盖率报告。
"""

from __future__ import annotations

import re
from typing import Any

from backend.ml.lexicon import ALL_LEXICON, SIGN_BY_GLOSS

# Everyday Chinese colloquialisms, synonyms, and Arabic numerals -> canonical CSL glosses
SYNONYM_MAP: dict[str, list[str]] = {
    # Greetings & social
    "您好": ["你好"],
    "哈喽": ["你好"],
    "嗨": ["你好"],
    "早上": ["早上好"],
    "早晨": ["早安"],
    "晚间": ["晚上好"],
    "谢谢你": ["谢谢"],
    "多谢": ["谢谢"],
    "非常感谢": ["感谢"],
    "拜拜": ["再见"],
    "回见": ["再见"],
    "不好意思": ["对不起"],
    "真抱歉": ["抱歉"],
    "没事": ["没关系"],
    "没事儿": ["没关系"],
    "不用谢": ["不客气"],
    "别客气": ["不客气"],
    "打扰一下": ["打扰"],
    "稍等": ["等一下"],
    "等会": ["等一下"],
    "请等一下": ["等一下"],
    "懂了": ["明白"],
    "知道了": ["知道"],
    "清楚": ["明白"],
    "不清楚": ["不知道"],
    "不懂": ["不知道"],
    "叫什么": ["名字"],
    "姓名": ["名字"],
    "赞成": ["同意"],
    "反对": ["不同意"],
    "行": ["可以"],
    "好": ["对"],
    "好的": ["对"],
    "没错": ["对"],
    "不对": ["错"],
    "不行": ["不能"],
    "不可以": ["不能"],
    "没": ["没有"],
    # Emergency & medical
    "帮帮我": ["帮助"],
    "帮忙": ["帮助"],
    "求助": ["帮助"],
    "大夫": ["医生"],
    "看病": ["医院"],
    "看医生": ["医生"],
    "急诊室": ["急诊"],
    "挂急诊": ["急诊", "挂号"],
    "派出所": ["警察"],
    "民警": ["警察"],
    "痛": ["疼痛"],
    "疼": ["疼痛"],
    "头痛": ["头疼"],
    "腹痛": ["肚子痛"],
    "肚子疼": ["肚子痛"],
    "发高烧": ["发烧"],
    "高烧": ["发烧"],
    "生病了": ["生病"],
    "哪儿": ["在哪里"],
    "哪里": ["在哪里"],
    "怎么走": ["在哪里"],
    "在哪": ["在哪里"],
    "火灾": ["着火"],
    "起火": ["着火"],
    "停": ["停止"],
    "停下": ["停止"],
    "别动": ["停止"],
    "当心": ["小心"],
    "留神": ["小心"],
    "安全出口": ["出口"],
    # Daily life & places
    "洗手间": ["厕所"],
    "卫生间": ["厕所"],
    "茅房": ["厕所"],
    "饭店": ["餐厅"],
    "食堂": ["餐厅"],
    "餐馆": ["餐厅"],
    "公交车": ["公交"],
    "巴士": ["公交"],
    "轻轨": ["地铁"],
    "动车": ["高铁"],
    "打车": ["出租车"],
    "的士": ["出租车"],
    "网约车": ["出租车"],
    "购物": ["买东西"],
    "逛超市": ["超市", "买东西"],
    "买单": ["结账"],
    "付钱": ["结账"],
    "付款": ["结账"],
    "多少钱": ["钱"],
    "费用": ["钱"],
    "价格": ["钱"],
    "喝水": ["水"],
    "饮水": ["水"],
    "用餐": ["吃饭"],
    "干饭": ["吃饭"],
    "午饭": ["吃饭"],
    "晚饭": ["吃饭"],
    "早饭": ["吃饭"],
    "读书": ["看书"],
    "阅读": ["看书"],
    "回家": ["家"],
    "家里": ["家"],
    "上学": ["学校"],
    "校园": ["学校"],
    "上班": ["工作"],
    "干活": ["工作"],
    "单位": ["公司"],
    "办公室": ["公司"],
    "屋子": ["房间"],
    "房子": ["房间"],
    "宿舍": ["房间"],
    "步行": ["走路"],
    "散步": ["走路"],
    "照相": ["拍照"],
    "合影": ["拍照"],
    "拍张照": ["拍照"],
    "WiFi": ["网络"],
    "wifi": ["网络"],
    "WIFI": ["网络"],
    "上网": ["网络"],
    "联网": ["网络"],
    "笔记本": ["电脑"],
    "打电话给": ["打电话"],
    "联系我": ["联系", "我"],
    "几点": ["时间"],
    "几点了": ["时间"],
    "想要": ["需要"],
    "想": ["需要"],
    "要": ["需要"],
    "需要去": ["需要"],
    "需要找": ["需要"],
    "需要喝": ["需要"],
    "需要带": ["需要"],
    "坐高铁": ["高铁"],
    "坐火车": ["火车"],
    "坐飞机": ["飞机"],
    "坐地铁": ["地铁"],
    "坐公交": ["公交"],
    "打出租车": ["出租车"],
    "写作业": ["作业"],
    "做作业": ["作业"],
    "带雨伞": ["雨伞"],
    "带伞": ["雨伞"],
    "雨衣": ["雨伞"],
    "戴眼镜": ["眼镜"],
    "喝咖啡": ["咖啡"],
    "吃水果": ["水果"],
    "穿衣服": ["衣服"],
    "忘了": ["忘记"],
    "记牢": ["记住"],
    "找": ["寻找"],
    "等": ["等待"],
    "完成": ["结束"],
    "完毕": ["结束"],
    # Pronouns, family & emotions
    "咱们": ["我们"],
    "大家": ["我们"],
    "她": ["他"],
    "它": ["他"],
    "父亲": ["爸爸"],
    "老爸": ["爸爸"],
    "母亲": ["妈妈"],
    "老妈": ["妈妈"],
    "教授": ["老师"],
    "快乐": ["开心"],
    "愉快": ["开心"],
    "喜悦": ["高兴"],
    "伤心": ["难过"],
    "委屈": ["难过"],
    "焦虑": ["紧张"],
    "忧虑": ["担心"],
    "美丽": ["漂亮"],
    "好看": ["漂亮"],
    "机灵": ["聪明"],
    "智慧": ["聪明"],
    "舒适": ["舒服"],
    "自豪": ["骄傲"],
    "愤怒": ["生气"],
    "发火": ["生气"],
    "恐惧": ["害怕"],
    "怕": ["害怕"],
    "饥饿": ["饿"],
    "肚子饿": ["饿"],
    "口渴": ["渴"],
    "疲惫": ["累"],
    "辛苦": ["累"],
    "昂贵": ["贵"],
    "实惠": ["便宜"],
    "炎热": ["热"],
    "寒冷": ["冷"],
    "晴朗": ["晴天"],
    "出太阳": ["太阳"],
    "阳光": ["太阳"],
    "下大雨": ["下雨"],
    "雨": ["下雨"],
    "雪": ["下雪"],
    "急速": ["快"],
    "赶紧": ["快"],
    "缓慢": ["慢"],
    "慢慢": ["慢"],
    "共同": ["一起"],
    "一同": ["一起"],
    "协作": ["合作"],
    "胜利": ["成功"],
    "祝贺": ["恭喜"],
    "祝愿": ["祝福"],
    "楼下": ["下面"],
    "下方": ["下面"],
    # Numbers
    "0": ["零"],
    "1": ["一"],
    "2": ["二"],
    "两": ["二"],
    "3": ["三"],
    "4": ["四"],
    "5": ["五"],
    "6": ["六"],
    "7": ["七"],
    "8": ["八"],
    "9": ["九"],
    "10": ["十"],
}

# Pure Chinese grammatical particles / fillers omitted in CSL gloss streams
SKIP_CHARS = set(" ，。！？、；：“”‘’（）()[]【】…—-.,!?;:'\"\n\t\r的了呢吧啊呀哦嗯嘛很挺真太都在和与跟就也还把被给着过正正在请去坐喝带吃穿打")


class ChineseTextToSignTranslator:
    """Reverse translator: Chinese text / speech transcript -> CSL gloss sequence + 3D animation plan."""

    def translate_text(
        self,
        text: str,
        extra_custom_signs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        raw = (text or "").strip()
        if not raw:
            return {
                "input_text": "",
                "glosses": [],
                "matched_items": [],
                "unmatched_tokens": [],
                "coverage": 0.0,
                "csl_notes": "请输入中文语句或点击语音输入。",
            }

        # Build lookup dictionary including custom signs dynamically
        gloss_lookup: dict[str, dict[str, Any]] = dict(SIGN_BY_GLOSS)
        if extra_custom_signs:
            for cs in extra_custom_signs:
                if cs.get("gloss") and cs["gloss"] not in gloss_lookup:
                    gloss_lookup[cs["gloss"]] = cs

        # Build combined phrase table sorted by descending key length (greedy longest-match)
        phrase_map: dict[str, list[str]] = {}
        for g in gloss_lookup:
            if len(g) >= 1 and not re.match(r"^[A-Z]$", g):
                phrase_map[g] = [g]
        for k, v in SYNONYM_MAP.items():
            if k not in phrase_map:
                phrase_map[k] = list(v)

        max_len = max((len(k) for k in phrase_map), default=4)

        matched_items: list[dict[str, Any]] = []
        unmatched_chars: list[str] = []
        skipped_particles: list[str] = []

        i = 0
        n = len(raw)
        while i < n:
            ch = raw[i]

            # 1. Greedy longest match against lexicon + synonyms
            found_key: str | None = None
            upper_bound = min(max_len, n - i)
            for length in range(upper_bound, 0, -1):
                sub = raw[i : i + length]
                if sub in phrase_map:
                    found_key = sub
                    break

            if found_key is not None:
                for target_gloss in phrase_map[found_key]:
                    info = gloss_lookup.get(target_gloss, {})
                    matched_items.append({
                        "gloss": target_gloss,
                        "source_token": found_key,
                        "hand_mode": info.get("hand_mode", "single"),
                        "pinyin": info.get("pinyin", ""),
                        "category": info.get("category", "手语词汇"),
                        "handshape": info.get("handshape", ""),
                        "description": info.get("description", ""),
                    })
                i += len(found_key)
                continue

            # 2. ASCII letters -> route to 26-letter Chinese Fingerspelling branch!
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                letter = ch.upper()
                info = gloss_lookup.get(letter, {})
                matched_items.append({
                    "gloss": letter,
                    "source_token": ch,
                    "hand_mode": "fingerspell",
                    "pinyin": letter.lower(),
                    "category": "汉语指拼",
                    "handshape": info.get("handshape", f"汉语手指字母 ({letter})"),
                    "description": info.get("description", f"汉语手指字母 {letter}"),
                })
                i += 1
                continue

            # 3. Skip punctuation & pure Chinese function particles omitted in CSL
            if ch in SKIP_CHARS:
                if ch.strip() and ch not in "，。！？、；：“”‘’（）()[]【】…—-.,!?;:'\"":
                    skipped_particles.append(ch)
                i += 1
                continue

            # 4. Unmatched out-of-vocabulary character
            unmatched_chars.append(ch)
            i += 1

        # Deduplicate adjacent identical non-fingerspelling word glosses
        final_items: list[dict[str, Any]] = []
        for item in matched_items:
            if (
                final_items
                and final_items[-1]["gloss"] == item["gloss"]
                and item["hand_mode"] != "fingerspell"
            ):
                continue
            final_items.append(item)

        glosses = [it["gloss"] for it in final_items]
        meaningful_total = len(final_items) + len(unmatched_chars)
        coverage = round(len(final_items) / meaningful_total, 3) if meaningful_total > 0 else 0.0

        notes_parts: list[str] = [f"已解析为 {len(final_items)} 个手语动作序列"]
        fs_count = sum(1 for it in final_items if it["hand_mode"] == "fingerspell")
        dual_count = sum(1 for it in final_items if it["hand_mode"] == "two")
        if dual_count > 0:
            notes_parts.append(f"含 {dual_count} 个双手手语")
        if fs_count > 0:
            notes_parts.append(f"含 {fs_count} 个指拼字母")
        if skipped_particles:
            uniq_p = "".join(dict.fromkeys(skipped_particles))
            notes_parts.append(f"按手语习惯精简虚词「{uniq_p}」")
        if unmatched_chars:
            uniq_u = "".join(dict.fromkeys(unmatched_chars))
            notes_parts.append(f"词表外未收录字「{uniq_u}」（可用英文字母指拼或自定义录入补充）")

        return {
            "input_text": raw,
            "glosses": glosses,
            "matched_items": final_items,
            "unmatched_tokens": list(dict.fromkeys(unmatched_chars)),
            "coverage": coverage,
            "csl_notes": "，".join(notes_parts) + "。",
        }
