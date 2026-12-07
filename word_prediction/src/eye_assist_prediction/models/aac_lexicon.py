"""Curated Bilingual (Arabic & English) AAC Everyday Communication Bank.

Covers all 6 required EyeAssist AAC domains:
  1. Needs & requests
  2. Feelings & emotions
  3. Daily activities
  4. Common questions & responses
  5. Food, drink, comfort & assistance
  6. Frequently used personal phrases

Arabic coverage intentionally blends clear Modern Standard Arabic (MSA) with widely used
everyday conversational forms across Egyptian, Levantine, Gulf, and Maghrebi speech so users
are never restricted to a single rigid dialect.

License: Project-authored for EyeAssist (Apache-2.0), informed by public AAC domain concepts
(Vertanen EMNLP 2011; Will Wade AACConversations CC BY 4.0 — no restricted text copied).
"""

from __future__ import annotations

# High-utility starter words when the composition box is empty (ordered by AAC priority)
AAC_STARTERS_EN: tuple[str, ...] = (
    "I",
    "Please",
    "Can",
    "Help",
    "Thank",
    "Yes",
    "No",
    "My",
    "What",
    "Where",
)

AAC_STARTERS_AR: tuple[str, ...] = (
    "أنا",
    "ممكن",
    "أريد",
    "عايز",
    "لو",
    "شكراً",
    "نعم",
    "لا",
    "عندي",
    "حاسس",
)

# Representative AAC corpus sentences used to build domain N-gram & unigram priors.
# Covers MSA + Egyptian + Levantine + Gulf everyday assistive expressions + English AAC.
AAC_DOMAIN_SENTENCES_EN: tuple[str, ...] = (
    # 1. Needs & requests
    "I need help please",
    "I need some water please",
    "I need my medicine now",
    "I need to use the bathroom",
    "I need to rest for a while",
    "Please help me sit up",
    "Please help me lie down",
    "Please adjust my pillow",
    "Please adjust my chair",
    "Please open the window",
    "Please close the window",
    "Please close the door",
    "Please turn on the light",
    "Please turn off the light",
    "Please turn on the air conditioner",
    "Please call my doctor",
    "Please call my family",
    "Please call my mom",
    "Please bring me a blanket",
    "Can you help me please",
    "Can you hear me clearly",
    "Can we wait a minute",
    "Could you repeat that please",
    # 2. Feelings & emotions
    "I feel very tired today",
    "I feel much better now",
    "I feel cold right now",
    "I feel hot right now",
    "I feel anxious and worried",
    "I feel happy to see you",
    "I feel dizzy right now",
    "I am in pain right now",
    "I have pain in my back",
    "I have pain in my head",
    "I have pain in my legs",
    "I have a headache today",
    "I am comfortable thank you",
    "I am uncomfortable in this position",
    # 3. Daily activities
    "I want to sleep now",
    "I want to wake up",
    "I want to go outside",
    "I want to watch television",
    "I want to read a book",
    "I want to listen to music",
    "I want to talk to you",
    "I want to wash my hands",
    "I want to brush my teeth",
    "I have an appointment with the doctor",
    # 4. Common questions & responses
    "Yes please thank you",
    "No thank you",
    "Thank you very much",
    "Thank you for helping me",
    "What time is it now",
    "When is the doctor coming",
    "Where is my phone",
    "Where are my glasses",
    "How are you doing today",
    "I understand what you mean",
    "I do not know yet",
    "Wait a moment please",
    # 5. Food, drink, comfort & assistance
    "I want to drink water",
    "I want to drink warm tea",
    "I want to drink juice",
    "I want to drink coffee",
    "I am thirsty right now",
    "I am hungry right now",
    "I want something to eat",
    "I want soup or rice",
    "The room is too cold",
    "The room is too hot",
    "The light is too bright",
    "My neck hurts please adjust the pillow",
    "I cannot breathe comfortably",
    # 6. Frequent personal phrases
    "Good morning how are you",
    "Good night see you tomorrow",
    "I love you very much",
    "Please stay with me",
    "Give me a little time to type",
)

AAC_DOMAIN_SENTENCES_AR: tuple[str, ...] = (
    # 1. Needs & requests (MSA + Egyptian + Levantine + Gulf)
    "أنا أحتاج مساعدة من فضلك",
    "أنا محتاج مساعدة لو سمحت",
    "ممكن تساعدني لو سمحت",
    "لو سمحت أنا محتاج مياه",
    "لو سمحت أريد أشرب ماء",
    "أنا عايز أشرب مية دلوقتي",
    "بدي أشرب مي لو سمحت",
    "أبي أشرب ماي الحين",
    "أنا محتاج الدواء في ميعاده",
    "أريد أخذ دوائي الآن",
    "ممكن توديني الحمام لو سمحت",
    "أحتاج الذهاب إلى الحمام",
    "ممكن تعدل المخدة تحت رأسي",
    "ممكن ترفع السرير شوية",
    "ممكن تنزل السرير شوية",
    "ممكن تعدل الكرسي لو سمحت",
    "ممكن تفتح الشباك عشان الهواء",
    "ممكن تقفل الشباك الجو برد",
    "ممكن تقفل الباب لو سمحت",
    "ممكن تطفي النور عايز أنام",
    "ممكن تشغل النور لو سمحت",
    "ممكن تشغل التكييف الجو حر",
    "ممكن تتصل بالدكتور ضروري",
    "ممكن تنادي أهلي لو سمحت",
    "ممكن تجيب لي بطانية",
    # 2. Feelings & emotions
    "أنا أشعر بألم شديد",
    "أنا حاسس بألم في ظهري",
    "حاسس بوجع في راسي",
    "عندي صداع جامد النهارده",
    "أنا تعبان جداً ومحتاج أرتاح",
    "أنا مرهق وأريد أن أنام",
    "أنا حاسس إني أحسن الحمد لله",
    "أنا بخير والحمد لله",
    "أنا بردان ممكن غطاء",
    "أنا حران جداً دلوقتي",
    "أنا قلقان شوية خليك جنبي",
    "أنا مبسوط إني شايفكم",
    "حاسس بدوخة لو سمحت خليك معي",
    "أنا مرتاح كده شكراً",
    "القعدة مش مريحة ممكن تغير وضعي",
    # 3. Daily activities
    "أنا عايز أنام دلوقتي",
    "أريد أن أستريح قليلاً",
    "عايز أقعد على الكرسي",
    "بدي أطلع بره شوية",
    "عايز أتفرج على التلفزيون",
    "أريد أسمع قرآن أو موسيقى",
    "عايز أتكلم معاك في موضوع",
    "عندي موعد مع الدكتور بكرة",
    "محتاج أغسل وشي وإيدي",
    # 4. Common questions & responses
    "نعم لو سمحت",
    "أيوة تمام شكراً",
    "لا شكراً مش دلوقتي",
    "شكراً جزيلاً على مساعدتك",
    "الله يخليك شكراً تعبتك معايا",
    "الساعة كام دلوقتي",
    "إمتى الدكتور هييجي",
    "متى موعد الدواء القادم",
    "فين النظارة بتاعتي",
    "فين الموبايل بتاعي",
    "كيف حالك اليوم",
    "عامل إيه النهارده",
    "استنى لحظة بكتب لك",
    # 5. Food, drink, comfort & assistance
    "أنا عطشان عايز أشرب مياه",
    "أنا جعان عايز آكل حاجة خفيفة",
    "ممكن كوب شاي دافئ",
    "ممكن عصير برتقال",
    "ممكن شوربة دافئة",
    "النور عالي قوي على عيني",
    "الصوت عالي ممكن نوطي الصوت",
    "مش قادر أتنفس كويس ساعدني",
    # 6. Frequent personal & mixed everyday phrases
    "صباح الخير عاملين إيه",
    "تصبح على خير",
    "خليك قاعد معايا شوية",
    "أنا بحبكم جداً",
    # Natural Arabic-English code-switching examples common in clinic/home use
    "أنا عندي appointment مع ال doctor بكرة",
    "ممكن تبعت message لل doctor لو سمحت",
    "Please هات لي ال medicine والمياه",
    "ال doctor قال إني محتاج rest النهارده",
    "أنا حاسس بـ pain في ظهري",
    "ممكن تشوف ال mobile بتاعي لو سمحت",
    "Can you تجيب لي مياه please",
)

# Supplemental conversational lexicon (open-domain everyday words so prefix completion
# works cleanly even when optional `wordfreq` is not installed).
CORE_CONVERSATIONAL_WORDS_EN: tuple[str, ...] = (
    "the", "to", "and", "you", "me", "my", "is", "are", "was", "were", "have", "has", "had",
    "want", "need", "feel", "would", "like", "can", "could", "will", "please", "help", "thank",
    "thanks", "water", "medicine", "medication", "doctor", "nurse", "hospital", "pain", "tired",
    "sleep", "sleepy", "hungry", "thirsty", "cold", "hot", "warm", "pillow", "blanket", "bed",
    "chair", "wheelchair", "bathroom", "toilet", "window", "door", "light", "lights", "phone",
    "glasses", "family", "mother", "mom", "father", "dad", "brother", "sister", "friend",
    "morning", "afternoon", "evening", "night", "today", "tomorrow", "yesterday", "now", "later",
    "soon", "minute", "moment", "time", "hour", "good", "better", "much", "very", "little",
    "more", "less", "yes", "no", "okay", "fine", "comfortable", "uncomfortable", "dizzy",
    "anxious", "happy", "sad", "worried", "head", "headache", "back", "neck", "chest", "arm",
    "leg", "legs", "hand", "hands", "stomach", "breathe", "breathing", "eat", "food", "soup",
    "rice", "bread", "tea", "coffee", "juice", "milk", "breakfast", "lunch", "dinner", "sit",
    "lie", "stand", "move", "adjust", "turn", "open", "close", "call", "message", "watch",
    "television", "music", "book", "read", "talk", "speak", "listen", "wait", "repeat",
    "understand", "know", "think", "remember", "forgot", "umbrella", "rain", "raining", "hotel",
    "table", "kitchen", "room", "outside", "inside", "home", "appointment", "meeting", "manager",
    "team", "client", "rest", "relax", "stay", "come", "go", "going", "bring", "give", "take",
    "drink", "drinks", "drinking", "drop", "drops", "dry", "dress", "drive", "doctors",
)

CORE_CONVERSATIONAL_WORDS_AR: tuple[str, ...] = (
    "أنا", "أنت", "انتم", "نحن", "هو", "هي", "من", "في", "على", "إلى", "عن", "مع", "هذا", "هذه",
    "أريد", "أحتاج", "محتاج", "عايز", "عاوز", "بدي", "أبي", "ممكن", "لو", "سمحت", "فضلك",
    "مساعدة", "تساعدني", "ساعدني", "شكراً", "شكرا", "نعم", "أيوة", "ايوه", "لا", "مش", "مو",
    "مياه", "ماء", "مية", "ماي", "مي", "شاي", "قهوة", "عصير", "حليب", "لبن", "شوربة", "أكل",
    "طعام", "فطور", "غداء", "عشاء", "عطشان", "جعان", "جوعان", "شبعان", "دواء", "الدواء",
    "دوائي", "علاج", "العلاج", "روشتة", "دكتور", "الدكتور", "طبيب", "الطبيب", "ممرضة",
    "مستشفى", "عيادة", "موعد", "ميعاد", "ألم", "بألم", "وجع", "بوجع", "صداع", "دوخة",
    "تعبان", "تعبانة", "مرهق", "نعسان", "قلقان", "خايف", "مبسوط", "سعيد", "زعلان", "مرتاح",
    "بردان", "حران", "برد", "حر", "دافئ", "حمام", "الحمام", "سرير", "السرير", "كرسي", "الكرسي",
    "مخدة", "المخدة", "وسادة", "بطانية", "غطاء", "شباك", "الشباك", "نافذة", "باب", "الباب",
    "نور", "النور", "ضوء", "تكييف", "التكييف", "تلفزيون", "التلفزيون", "موبايل", "الموبايل",
    "تليفون", "هاتف", "نظارة", "النظارة", "أهلي", "عائلتي", "أمي", "ماما", "أبي", "بابا",
    "أخي", "أختي", "صديقي", "ظهري", "رأسي", "راسي", "رقبتي", "صدري", "رجلي", "إيدي", "يدي",
    "عيني", "بطني", "أتنفس", "نفس", "أنام", "نوم", "أرتاح", "راحة", "أقعد", "أجلس", "أقوم",
    "أخرج", "أدخل", "آكل", "أشرب", "أتكلم", "أسمع", "أشوف", "تفتح", "تقفل", "تشغل", "تطفي",
    "تعدل", "ترفع", "تنزل", "تجيب", "توديني", "تتصل", "تنادي", "تبعت", "اليوم", "النهارده",
    "دلوقتي", "الآن", "الحين", "هلق", "بكرة", "غداً", "امبارح", "أمس", "بعدين", "شوية",
    "قليلاً", "جداً", "كتير", "وايد", "كويس", "بخير", "أحسن", "الحمد", "لله", "صباح", "الخير",
    "مساء", "تصبح", "استنى", "لحظة", "دقيقة", "الساعة", "كام", "إمتى", "متى", "فين", "وين",
    "أين", "كيف", "عامل", "إيه", "خليك", "معايا", "جنبي",
)

# Junk / journalistic / toxic / markup tokens suppressed from AAC keyboard suggestions
SUPPRESSED_TOKENS: frozenset[str] = frozenset(
    {
        "http", "https", "www", "com", "org", "html", "nbsp", "amp", "quot",
        "kill", "suicide", "die", "idiot", "stupid",
    }
)
