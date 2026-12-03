import json
import re
import streamlit as st

from reference_chat.harness import EXAMPLES, Harness
from reference_chat.index import build_index

st.set_page_config(page_title="Справочник DDI")
st.title("Справочник проверки источников DDI")
st.caption("Учебный корпус команды о проверке источников. Вопросы диагностики и лечения за пределами справочника.")


@st.cache_resource
def index_path():
    return build_index()


db = index_path()
with st.sidebar:
    st.subheader("Поиск по фрагментам")
    threshold = st.slider("Минимальное косинусное сходство", 0., 1., .15, .01)
    limit = st.slider("Число результатов", 1, 7, 7)
    model = st.toggle("Проверить цитату через LLM проекта", help="По умолчанию фрагмент выбирает локальная "
                      "униграммная модель. Для LLM нужны доступный провайдер и настройки DDI.")
    if st.button("Перестроить индекс"):
        build_index(db)
        st.success("Индекс обновлён")

history = st.session_state.setdefault("reference_dialog", [])
for turn in history:
    with st.chat_message("user"):
        st.write(turn.question)
    with st.chat_message("assistant"):
        if turn.answer:
            st.markdown(re.sub(r"\[([A-Z-]+)\]", lambda m:
                f"[{m[1]}](#{turn.file.stem}-{m[1].lower()})", turn.answer))
        last = turn.trace[-1]
        st.caption(f"Шаг {last['step']} · {last['tool']} · {turn.reason}")
        if turn.reason != "готово":
            st.info(turn.reason)
        if turn.pending:
            agree, reject = st.columns(2)
            if agree.button("Разрешить один вызов", key=turn.file.stem+"yes"):
                turn.advance(True)
                st.rerun()
            if reject.button("Отклонить", key=turn.file.stem+"no"):
                turn.advance(False)
                st.rerun()
        if turn.found:
            with st.expander("Найденные фрагменты", expanded=True):
                for r in turn.found:
                    status = "архив" if r["status"] == "archive" else "действует"
                    with st.container(border=True):
                        st.html(f'<span id="{turn.file.stem}-{r["id"].lower()}"></span>')
                        st.markdown(f"**{r['id']}** · {r['source']} · {r['version']} · {status}")
                        st.caption(f"Косинусное сходство {r['score']:.3f}")
                        st.write(r["text"])
        with st.expander("Трасса JSONL"):
            st.code("\n".join(json.dumps(line, ensure_ascii=False) for line in turn.trace), language="jsonl")

pending = bool(history and history[-1].pending)
with st.expander("Вопросы для демонстрации"):
    example = st.selectbox("Вопрос", EXAMPLES)
    send_example = st.button("Задать вопрос", disabled=pending)
query = st.chat_input("Спросите о проверке источников", disabled=pending, max_chars=500)
if send_example:
    query = example
if query:
    turn = Harness(query, db, threshold, limit, model)
    turn.advance()
    history.append(turn)
    st.rerun()
