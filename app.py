# Streamlit girişi: ortak PDF/FAISS + kullanıcı başına ayrı sohbet oturumu.
from pathlib import Path
import os
import time

import streamlit as st
import streamlit.components.v1 as components

# Cloud'daki E5 ayarlarını model import edilmeden önce uygula; açık ortam ayarı önceliklidir.
try:
    for setting in ("E5_BACKEND", "E5_ONNX_MODEL", "E5_ONNX_FILE", "E5_MODEL_PATH", "E5_MODEL_NAME",
                    "E5_DEVICE", "E5_DTYPE", "E5_NUM_THREADS", "E5_BATCH_SIZE", "E5_CACHE_MB", "E5_REVISION"):
        value = st.secrets.get(setting)
        if value is not None:
            os.environ.setdefault(setting, str(value))
except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
    pass

from frontend import component_directory, startup_screen, translate_ui

ROOT = Path(__file__).resolve().parent
# Üç dosya birlikte güncellenmelidir: yeni runtime fark protokolü eski JS ile karıştırılmamalı.
# Şema anahtarı, hot-reload sırasında eski Session/component nesnesinin tekrar kullanılmasını önler.
SESSION_SCHEMA_VERSION = "2026-11-04-luna6-ui-en-v4"


def ui_language():
    value = st.session_state.get("ui_language", st.query_params.get("language", "tr"))
    return "en" if value == "en" else "tr"


@st.cache_resource
def component_definition(schema_version):
    return components.declare_component("research_studio", path=component_directory())


@st.cache_resource
def document_store(schema_version):
    from engine import DocumentStore
    return DocumentStore(os.getenv("RESEARCH_DATA_DIR", str(ROOT / "saved_documents")))


def api_key():
    try:
        key = str(st.secrets.get("OPENAI_API_KEY", ""))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        key = ""
    return key or os.getenv("OPENAI_API_KEY", "")


@st.cache_resource
def shared_knowledge_base(schema_version):
    from engine import SharedKnowledgeBase
    # Bu nesne process boyunca TEK'tir: bütün kullanıcılar aynı PDF/FAISS indeksine bağlanır.
    return SharedKnowledgeBase(
        api_key=api_key(),
        store=document_store(schema_version),
        default_pdf=os.getenv("DEFAULT_PDF_PATH", str(ROOT / "default.pdf")),
    )


def receive_command(command=None):
    # Her browser kendi Session'ına komut yollar; Session yalnız chat state'ini taşır.
    command = command or st.session_state.get("research-studio")
    if command and command.get("id") != st.session_state.get("_last_research_command"):
        language = command.get("language")
        language_changed = language in ("tr", "en") and language != ui_language()
        if language in ("tr", "en"):
            st.session_state["ui_language"] = language
            if st.query_params.get("language") != language:
                st.query_params["language"] = language
        session = st.session_state.research_session
        session.dispatch(command)
        st.session_state["_last_research_command"] = command.get("id")
        if command.get("action") == "open_pdf_upload" and (session.error or {}).get("id") != command.get("id"):
            st.session_state["_pdf_dialog_language"] = "en" if command.get("language") == "en" else "tr"
            st.session_state["_pdf_dialog_pending"] = True
        if language_changed:
            st.rerun()


def dismiss_pdf_upload():
    st.session_state["_pdf_dialog_open"] = False


def pdf_upload_dialog():
    english = ui_language() == "en"
    def label(turkish, translation):
        return translation if english else turkish

    session = st.session_state.research_session
    shared = session.knowledge.snapshot_for(session)
    st.caption(label(
        "Seçili PDF’ler ortak belge koleksiyonunu günceller. En fazla 8 PDF, dosya başına 20 MB, toplam 80 MB.",
        "The selected PDFs update the shared collection. Up to 8 PDFs, 20 MB per file and 80 MB in total."))
    info = shared["embedding_engine"]
    st.caption(f"E5: {info['backend'].upper()} / {info['device'].upper()} · {info['threads']} thread · {info['file']}")
    epoch = st.session_state.get("_pdf_upload_epoch", 0)
    uploaded = st.file_uploader(label("PDF seç veya buraya sürükle", "Choose or drop PDFs"), type=["pdf"],
                                max_upload_size=20, accept_multiple_files=True, key=f"native-pdf-{epoch}",
                                disabled=bool(shared["busy"] or session.busy or not shared["storage_ready"]))
    profile = (shared.get("ingestion") or {}).get("profile")
    with st.expander(label("Açılış süreleri", "Startup timing")):
        st.json({"startup": shared["startup_profile"], "model": shared["model_loading"],
                 "app_initialization_seconds": st.session_state.get("_app_initialization_seconds"),
                 "post_script_gc": st.get_option("runner.postScriptGC"),
                 "refresh_seconds": STUDIO_REFRESH_SECONDS})
    if profile:
        with st.expander(label("Son PDF işleminin süreleri", "Latest PDF processing timings")):
            st.json(profile)
    store = session.knowledge.store
    if store and store._path("default").is_file():
        with st.expander(label("Varsayılan PDF indeksini kaydet", "Save the default PDF index")):
            st.caption(label(
                "Hazır indeksi default.pdf ile aynı klasöre default.index.zip adıyla ekle.",
                "Save default.index.zip next to default.pdf to reuse the index on startup."))
            st.download_button(label("Varsayılan PDF indeksini indir", "Download the default PDF index"), data=store.export_default,
                               file_name="default.index.zip", mime="application/zip", on_click="ignore")
    if uploaded:
        try:
            session.start_native_pdf_upload(uploaded)
        except (ValueError, OSError) as error:
            st.error(translate_ui(str(error), ui_language()))
        else:
            st.session_state["_pdf_dialog_open"] = False
            st.session_state["_pdf_upload_epoch"] = epoch + 1
            st.rerun()


# Fragment bütün uygulamayı değil bu bileşeni yoklar. Asıl hesaplama Session işçilerindedir.
# [D48] 250 ms (4 Hz) metni iri sıçramalarla gösteriyordu. 100 ms'de küçük
# fark paketleri alınır; değişiklik yoksa motor yalnız heartbeat üretir.
def studio_refresh_interval():
    # 100 ms yalnız bu kullanıcının canlı cevabı/ek dosya isteği için gereklidir.
    # Model/PDF başlangıcında ve boşta 1 Hz yeterlidir; her ziyaretçi için
    # saniyede on Streamlit çalıştırması E5 ile aynı CPU'yu tüketmesin.
    session = st.session_state.get("research_session")
    if session is None or not session.knowledge.bootstrap_complete or session.knowledge.busy:
        return 1.0
    return 0.1 if session.busy or session.pending_view is not None or (
        session.viewer_worker is not None and session.viewer_worker.is_alive()) else 1.0


STUDIO_REFRESH_SECONDS = studio_refresh_interval()


@st.fragment(run_every=STUDIO_REFRESH_SECONDS)
def studio():
    # OPTİMİZASYON: yalnız bu fragment yenilenir; PDF/model yükleme cache'tedir.
    # Hazır sunucu durumunun tarayıcıya ulaşması bu yoklama aralığını da bekleyebilir.
    session = st.session_state.research_session
    # Sadece durum değişince tam rerun: yeni fragment doğru hızla kaydolur.
    # Her heartbeat'te yeniden kurulum veya model/PDF başlatma yapılmaz.
    if studio_refresh_interval() != STUDIO_REFRESH_SECONDS:
        st.rerun()
    shared = session.knowledge.snapshot_for(session)
    # Ana bileşen ilk kez yalnız bootstrap tamamlanınca oluşturulur. Böylece
    # hazır default PDF varken boş belge ekranı önce çizilip sonra değiştirilmez.
    if not shared["bootstrap_complete"]:
        with st.container(key="pdf-startup"):
            # Yalnız gerçek aşama/sayaçları göster; süreyi ilerleme yüzdesine dönüştürme.
            st.html(startup_screen(shared, time.perf_counter() - session.knowledge.bootstrap_started, ui_language()))
        return
    if shared["bootstrap_error"] and not st.session_state.get("_startup_recovery"):
        with st.container(key="pdf-startup"):
            st.error(translate_ui(shared["bootstrap_error"], ui_language()))
            if st.button(translate_ui("Başka PDF yükle", ui_language()), key="startup-recovery"):
                st.session_state["_startup_recovery"] = True
                st.session_state["_pdf_dialog_open"] = True
                st.rerun()
        return
    command = component_definition(SESSION_SCHEMA_VERSION)(
        # Aynı fragment'te ortak durum kilidini/model profilini ikinci kez okuma.
        snapshot=session.snapshot(incremental=True, shared=shared),
        key="research-studio",
        default=None,
        on_change=receive_command,
    )
    receive_command(command)
    if st.session_state.pop("_pdf_dialog_pending", False):
        st.session_state["_pdf_dialog_open"] = True
        st.session_state["_pdf_upload_epoch"] = st.session_state.get("_pdf_upload_epoch", 0) + 1
        st.rerun()


def main():
    st.set_page_config(
        page_title=translate_ui("Akıllı Asistan", ui_language()),
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        html,body,[data-testid="stAppViewContainer"],.stApp{margin:0;padding:0;background:#fafbfc}
        [data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu,footer{display:none}
        .stMainBlockContainer,.block-container{max-width:none;padding:0!important}
        [data-testid="stVerticalBlock"]{gap:0}
        .st-key-pdf-startup{max-width:780px;margin:clamp(32px,9vh,100px) auto 0;padding:24px}
        iframe[title*="research_studio"]{display:block;width:100%;border:0}
        /* DÜZELTME [D34]: Streamlit rerun sırasında eski elementin opacity'sini düşürür.
           Bu element bütün sohbet iframe'ini içerdiği için tüm ekran soluyordu.
           Yalnız bu bileşeni görünür tut; diğer Streamlit elementlerini etkileme.
           Gerçek bekleme, iframe içindeki Gönderiliyor/Aranıyor durumuyla gösterilir. */
        [data-testid="stElementContainer"]:has(iframe[title*="research_studio"]){opacity:1!important;transition:none!important}
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Kod/hot-reload sonrasında eski Session sınıfı canlı kalmasın.
    if st.session_state.get("_research_session_version") != SESSION_SCHEMA_VERSION:
        old = st.session_state.pop("research_session", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        st.session_state["_research_session_version"] = SESSION_SCHEMA_VERSION
        st.session_state.pop("_startup_recovery", None)

    # Session kullanıcıya özeldir; knowledge base ise st.cache_resource ile globaldir.
    if "research_session" not in st.session_state:
        # Model import'u ilk ekrandan önce sessizce bekletmesin; sıcak process'te
        # Python import cache'i ve ortak kaynak cache'i aynı modeli/indeksi kullanır.
        with st.spinner(translate_ui("Model ve ortak PDF başlatılıyor…", ui_language()), show_time=True):
            initialization_started = time.perf_counter()
            from engine import Session
            st.session_state.research_session = Session(shared_knowledge_base(SESSION_SCHEMA_VERSION))
            st.session_state["_app_initialization_seconds"] = time.perf_counter() - initialization_started

    studio()
    if st.session_state.get("_pdf_dialog_open"):
        title = ("Upload a shared PDF collection" if ui_language() == "en"
                 else "Ortak PDF koleksiyonu yükle")
        st.dialog(title, width="medium", on_dismiss=dismiss_pdf_upload)(pdf_upload_dialog)()


if __name__ == "__main__":
    # `python app.py` ile çalıştırıldığında kendisini Streamlit CLI olarak açar.
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        import sys
        from streamlit.web import cli

        sys.argv = [
            "streamlit",
            "run",
            "--server.headless=false",
            "--server.address=0.0.0.0",
            "--browser.gatherUsageStats=false",
            "--runner.postScriptGC=false",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ]
        raise SystemExit(cli.main())

    main()
