# Streamlit girişi: ortak PDF/FAISS + kullanıcı başına ayrı sohbet oturumu.
from pathlib import Path
import os

import streamlit as st
import streamlit.components.v1 as components

from engine import Session, DocumentStore, SharedKnowledgeBase
from frontend import component_directory

ROOT = Path(__file__).resolve().parent
# Üç dosya birlikte güncellenmelidir: yeni runtime fark protokolü eski JS ile karıştırılmamalı.
# Şema anahtarı, hot-reload sırasında eski Session/component nesnesinin tekrar kullanılmasını önler.
SESSION_SCHEMA_VERSION = "2026-09-17-streamlit-native-pdf-v19"


@st.cache_resource
def component_definition(schema_version):
    return components.declare_component("research_studio", path=component_directory())


@st.cache_resource
def document_store(schema_version):
    return DocumentStore(os.getenv("RESEARCH_DATA_DIR", str(ROOT / "saved_documents")))


def api_key():
    try:
        key = str(st.secrets.get("OPENAI_API_KEY", ""))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        key = ""
    return key or os.getenv("OPENAI_API_KEY", "")


@st.cache_resource
def shared_knowledge_base(schema_version):
    # Bu nesne process boyunca TEK'tir: bütün kullanıcılar aynı PDF/FAISS indeksine bağlanır.
    return SharedKnowledgeBase(
        api_key=api_key(),
        store=document_store(schema_version),
        default_pdf=os.getenv("DEFAULT_PDF_PATH", str(ROOT / "default.pdf")),
    )


# V1 custom component değeri setComponentValue() ile Python'a döner.
# Cloud dağıtımında komut yürütmesini yalnız on_change callback'ine bağlamak kırılgandı;
# component'in döndürdüğü command doğrudan fragment içinde dispatch edilir.
# command_id ayrıca burada filtrelenir; Session.seen_commands ikinci savunma katmanıdır.
def dispatch_component_command(session, command):
    if not isinstance(command, dict) or not isinstance(command.get("id"), str):
        return None
    ident = command["id"][:100]
    if st.session_state.get("_research_last_component_command") == ident:
        return None
    st.session_state["_research_last_component_command"] = ident
    session.dispatch(command)
    return command


# PDF aktarımı tamamen Streamlit'in kendi widget/fragment katmanında yapılır.
# Custom component yalnız sohbet/inspector arayüzünü taşır; PDF byte'ı veya
# "uploader aç" komutu artık iframe üzerinden geçirilmez.
NATIVE_PDF_KEY = "research_native_pdf_file_v17"


def _native_pdf_file_changed():
    """st.file_uploader callback: transfer bittikten sonra ingestion'ı başlat.

    Widget bir fragment içinde olduğu için bu callback tam sayfayı değil yalnız
    PDF fragment'ini yeniden çalıştırır. Burada st.rerun() bilerek yoktur.
    """
    session = st.session_state.get("research_session")
    uploaded = st.session_state.get(NATIVE_PDF_KEY)
    if uploaded is None:
        st.session_state["_native_pdf_error"] = ""
        return
    if session is None:
        st.session_state["_native_pdf_error"] = "Oturum henüz hazır değil."
        return
    try:
        session.start_native_pdf_upload(uploaded.name, uploaded, int(uploaded.size or 0))
    except Exception as exc:
        st.session_state["_native_pdf_error"] = str(exc)
    else:
        st.session_state["_native_pdf_error"] = ""


def _cancel_native_pdf():
    session = st.session_state.get("research_session")
    if session is not None:
        session.knowledge.cancel_ingest(session)


@st.fragment(run_every=0.5, key="native-pdf")
def native_pdf_controls():
    """Tek PDF upload yüzeyi: yalnız Streamlit native widget'ları."""
    session = st.session_state.research_session
    shared = session.knowledge.snapshot_for(session)
    ingestion = shared.get("ingestion") or {}
    busy = shared.get("busy") == "upload"
    ready = bool(shared.get("storage_ready"))
    label = "PDF · İşleniyor" if busy else "PDF yükle"

    with st.container(key="native_pdf_surface"):
        with st.popover(
            label,
            icon=":material/upload_file:",
            key="native_pdf_popover",
            on_change="ignore",
            help="Ortak PDF'yi yükle veya değiştir",
        ):
            st.file_uploader(
                "PDF dosyasını seçin veya buraya sürükleyin",
                type=["pdf"],
                accept_multiple_files=False,
                key=NATIVE_PDF_KEY,
                max_upload_size=20,
                disabled=(busy or not ready),
                on_change=_native_pdf_file_changed,
                width="stretch",
            )

            error = st.session_state.get("_native_pdf_error", "")
            if error:
                st.error(error)

            if not ready and not busy:
                st.info("Ortak PDF indeksi hazırlanıyor. Yükleme, indeks hazır olduğunda açılacak.")
            elif busy:
                message = str(ingestion.get("message") or shared.get("status") or "PDF hazırlanıyor…")
                done = int(ingestion.get("done", 0) or 0)
                total = int(ingestion.get("total", 0) or 0)
                if total > 0:
                    st.progress(min(1.0, max(0.0, done / total)), text=message)
                else:
                    st.info(message, icon=":material/hourglass_top:")
                if ingestion.get("cancellable"):
                    st.button(
                        "İptal",
                        key="native_pdf_cancel_v19",
                        on_click=_cancel_native_pdf,
                        use_container_width=True,
                    )
            else:
                active = shared.get("active_name")
                if active:
                    st.caption(f"Aktif PDF: {active}")
                elif shared.get("default_available"):
                    st.caption("Varsayılan PDF hazırlanıyor.")
                else:
                    st.caption("Henüz aktif PDF yok.")


# Fragment bütün uygulamayı değil bu bileşeni yoklar. Asıl hesaplama Session işçilerindedir.
# [D48] 250 ms (4 Hz) metni iri sıçramalarla gösteriyordu. 100 ms'de küçük
# fark paketleri alınır; değişiklik yoksa motor yalnız heartbeat üretir.
@st.fragment(run_every=0.1)
def studio():
    # OPTİMİZASYON: yalnız bu fragment yenilenir; PDF/model yükleme cache'tedir.
    # Hazır sunucu durumunun tarayıcıya ulaşması bu yoklama aralığını da bekleyebilir.
    session = st.session_state.research_session
    command = component_definition(SESSION_SCHEMA_VERSION)(
        snapshot=session.snapshot(incremental=True),
        key="research-studio",
        default=None,
    )
    dispatch_component_command(session, command)


def main():
    st.set_page_config(
        page_title="Akıllı Asistan",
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
        iframe[title*="research_studio"]{display:block;width:100%;border:0}
        /* DÜZELTME [D34]: Streamlit rerun sırasında eski elementin opacity'sini düşürür.
           Bu element bütün sohbet iframe'ini içerdiği için tüm ekran soluyordu.
           Yalnız bu bileşeni görünür tut; diğer Streamlit elementlerini etkileme.
           Gerçek bekleme, iframe içindeki Gönderiliyor/Aranıyor durumuyla gösterilir. */
        [data-testid="stElementContainer"]:has(iframe[title*="research_studio"]){opacity:1!important;transition:none!important}
        /* Tek PDF kontrolü native Streamlit'tir; üst bara eklenmez. */
        .st-key-native_pdf_surface{
            position:fixed!important;
            right:22px!important;
            bottom:108px!important;
            z-index:2147483000!important;
            width:auto!important;
        }
        .st-key-native_pdf_surface [data-testid="stPopover"]>button{
            min-height:40px!important;
            border-radius:999px!important;
            padding:0 14px!important;
            background:rgba(255,255,255,.96)!important;
            box-shadow:0 8px 24px rgba(15,23,42,.12)!important;
            backdrop-filter:blur(18px);
            -webkit-backdrop-filter:blur(18px);
        }
        @media(max-width:700px){
            .st-key-native_pdf_surface{right:14px!important;bottom:94px!important}
        }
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

    # Session kullanıcıya özeldir; knowledge base ise st.cache_resource ile globaldir.
    if "research_session" not in st.session_state:
        st.session_state.research_session = Session(shared_knowledge_base(SESSION_SCHEMA_VERSION))

    native_pdf_controls()
    studio()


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
