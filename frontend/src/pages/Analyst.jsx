import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client.js";
import Icon from "../components/ui/Icon.jsx";
import { Card, Pill, StateMessage } from "../components/ui/ui.jsx";
import Markdown from "../lib/markdown.jsx";
import { relativeTime } from "../lib/format.js";
import { useRouter } from "../lib/router.jsx";
import { SUGGESTED_QUESTIONS } from "./Overview.jsx";
import styles from "./Analyst.module.css";

const STATUS = {
  answered: ["Verified answer", "secondary"],
  answered_unverified_fallback: ["Verified summary", "tertiary"],
  clarification_needed: ["Needs clarification", "primary"],
  refused: ["Out of scope", "muted"],
  no_verified_answer: ["No verified answer", "error"],
  step_limit: ["Step limit reached", "error"],
  llm_unavailable: ["Model unavailable", "error"],
  error: ["Error", "error"],
};

const MORE_QUESTIONS = ["What was net realised revenue in March 2026?", "How did gross margin change from May to June 2026?"];

function errorText(error) {
  if (error.status === 409) return "This conversation is still answering a question. Wait for it to finish.";
  if (error.type === "analyst_not_configured")
    return "The AI Analyst is not configured on the server (it needs GROQ_API_KEY and LLM_MODEL).";
  if (error.type === "database_unavailable")
    return "The conversation database is unavailable, so the Analyst can't store answers right now.";
  return error.message || "The Analyst could not answer.";
}

function Turn({ turn }) {
  const [open, setOpen] = useState(false);
  const [label, tone] = STATUS[turn.status] || [turn.status, "muted"];
  const answer = turn.answer || {};
  const tools = answer.tool_calls || [];
  const citations = Array.isArray(answer.citations) ? answer.citations.length : Object.keys(answer.citations || {}).length;
  const notes = answer.data_notes || [];
  return (
    <div className={styles.turn}>
      <div className={styles.question}>
        <p>{turn.question}</p>
      </div>
      <div className={styles.answer}>
        <div className={styles.answerHead}>
          <span className={styles.answerWho}>
            <span className={styles.avatar}>
              <Icon name="psychology" size="1rem" />
            </span>
            BizOracle Analyst
          </span>
          <Pill badge tone={tone}>
            {label}
          </Pill>
        </div>
        <Markdown
          text={turn.markdown}
          classes={{
            root: styles.md,
            heading: styles.mdHeading,
            paragraph: styles.mdParagraph,
            list: styles.mdList,
            code: styles.mdCode,
            cite: styles.mdCite,
          }}
        />
        <div className={styles.answerFoot}>
          <span>
            {tools.length} tool call{tools.length === 1 ? "" : "s"} · {citations} citation{citations === 1 ? "" : "s"}
            {typeof turn.seconds === "number" ? ` · ${turn.seconds.toFixed(1)} s` : ""}
          </span>
          {tools.length || notes.length ? (
            <button type="button" className={styles.detailsToggle} onClick={() => setOpen((v) => !v)} aria-expanded={open}>
              {open ? "Hide details" : "Details"}
            </button>
          ) : null}
        </div>
        {open ? (
          <div className={styles.details}>
            {tools.length ? (
              <>
                <div className={styles.detailsLabel}>Tool calls</div>
                <ul className={styles.toolList}>
                  {tools.map((t, i) => (
                    <li key={i}>
                      <code>{t.name}</code>
                      {t.ok === false ? <span className={styles.toolFail}> failed</span> : null}
                    </li>
                  ))}
                </ul>
              </>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}

export default function Analyst() {
  const { search, navigate } = useRouter();
  const params = new URLSearchParams(search);
  const initialQuestion = params.get("q");
  const initialConversation = params.get("c");

  const [conversations, setConversations] = useState({ items: [], loading: true, error: null });
  const [activeId, setActiveId] = useState(initialConversation);
  const [turns, setTurns] = useState([]);
  const [threadState, setThreadState] = useState({ loading: false, error: null });
  const [pending, setPending] = useState(null);
  const [askError, setAskError] = useState(null);
  const [input, setInput] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
  const endRef = useRef(null);
  const askedRef = useRef(null);

  const loadConversations = useCallback(() => {
    setConversations((s) => ({ ...s, loading: true, error: null }));
    api.conversations(50).then(
      (items) => setConversations({ items: items || [], loading: false, error: null }),
      (error) => setConversations({ items: [], loading: false, error }),
    );
  }, []);

  useEffect(loadConversations, [loadConversations]);

  const openConversation = useCallback((id) => {
    setActiveId(id);
    setAskError(null);
    setHistoryOpen(false);
    if (!id) {
      setTurns([]);
      return;
    }
    setThreadState({ loading: true, error: null });
    api.conversation(id).then(
      (c) => {
        setTurns(c.turns || []);
        setThreadState({ loading: false, error: null });
      },
      (error) => {
        setTurns([]);
        setThreadState({ loading: false, error });
      },
    );
  }, []);

  const ask = useCallback(
    async (question, conversationId) => {
      const q = question.trim();
      if (!q || pending) return;
      setAskError(null);
      setPending(q);
      setInput("");
      try {
        const data = await api.ask(q, conversationId || undefined);
        setActiveId(data.conversation_id);
        setTurns((t) => [...t, data.turn]);
        navigate(`/app/analyst?c=${encodeURIComponent(data.conversation_id)}`, { replace: true });
        loadConversations();
      } catch (error) {
        if (error.data?.turn) {
          setActiveId(error.data.conversation_id);
          setTurns((t) => [...t, error.data.turn]);
          loadConversations();
        } else {
          setAskError(errorText(error));
          setInput(q);
        }
      } finally {
        setPending(null);
      }
    },
    [pending, navigate, loadConversations],
  );

  // Open the conversation from ?c=, or ask the question from ?q= (search box, alerts, chips) once.
  useEffect(() => {
    if (!initialQuestion) askedRef.current = null;
    if (initialQuestion && askedRef.current !== initialQuestion) {
      askedRef.current = initialQuestion;
      setActiveId(null);
      setTurns([]);
      ask(initialQuestion, null);
    } else if (initialConversation && initialConversation !== activeId) {
      openConversation(initialConversation);
    } else if (initialConversation && !turns.length && !threadState.loading && !pending) {
      openConversation(initialConversation);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialQuestion, initialConversation]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns.length, pending]);

  const submit = (event) => {
    event.preventDefault();
    ask(input, activeId);
  };

  const onKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      ask(input, activeId);
    }
  };

  const newConversation = () => {
    navigate("/app/analyst", { replace: true });
    openConversation(null);
  };

  const empty = !turns.length && !pending && !threadState.loading;

  return (
    <div className={styles.layout}>
      <aside className={`${styles.history} ${historyOpen ? styles.historyOpen : ""}`} aria-label="Conversations">
        <Card compact className={styles.historyCard}>
          <button type="button" className={styles.newButton} onClick={newConversation}>
            <Icon name="add" size="1.125rem" />
            New conversation
          </button>
          <div className={styles.historyLabel}>Recent</div>
          {conversations.loading || conversations.error || !conversations.items.length ? (
            <StateMessage
              loading={conversations.loading}
              error={conversations.error}
              onRetry={loadConversations}
              empty={!conversations.items.length}
              emptyText="No conversations yet."
            />
          ) : (
            <ul className={styles.historyList}>
              {conversations.items.map((c) => (
                <li key={c.id}>
                  <button
                    type="button"
                    className={`${styles.historyItem} ${c.id === activeId ? styles.historyActive : ""}`}
                    onClick={() => {
                      navigate(`/app/analyst?c=${encodeURIComponent(c.id)}`, { replace: true });
                      openConversation(c.id);
                    }}
                  >
                    <span className={styles.historyTitle}>{c.title || "Conversation"}</span>
                    <span className={styles.historyTime}>{relativeTime(c.updated_at)}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </aside>

      <Card className={styles.thread}>
        <div className={styles.threadHead}>
          <div className={styles.threadTitle}>
            <div className={styles.headIcon}>
              <Icon name="psychology" size="1.25rem" />
            </div>
            <div>
              <h1 className={styles.title}>AI Analyst</h1>
              <p className={styles.subtitle}>Answers grounded in the analytics tools, with citations</p>
            </div>
          </div>
          <button
            type="button"
            className={styles.historyToggle}
            onClick={() => setHistoryOpen((v) => !v)}
            aria-expanded={historyOpen}
          >
            <Icon name="history" size="1.125rem" />
            History
          </button>
        </div>

        <div className={styles.messages} aria-live="polite">
          {threadState.loading || threadState.error ? (
            <StateMessage loading={threadState.loading} error={threadState.error} />
          ) : null}
          {empty ? (
            <div className={styles.empty}>
              <p className={styles.emptyText}>
                Ask a question about sales, margins, products, inventory, customers, marketing or expenses. Every number in
                an answer comes from an analytics tool result and is checked before it is shown.
              </p>
              <div className={styles.chips}>
                {[...SUGGESTED_QUESTIONS, ...MORE_QUESTIONS].map((q) => (
                  <button key={q} type="button" className={styles.chip} onClick={() => ask(q, activeId)} disabled={Boolean(pending)}>
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : null}
          {turns.map((turn) => (
            <Turn key={turn.id || `${turn.question}-${turn.created_at}`} turn={turn} />
          ))}
          {pending ? (
            <div className={styles.turn}>
              <div className={styles.question}>
                <p>{pending}</p>
              </div>
              <div className={`${styles.answer} ${styles.thinking}`}>
                <span className={styles.pulse} />
                Analysing with the analytics tools… answers usually take 5–20 seconds.
              </div>
            </div>
          ) : null}
          <div ref={endRef} />
        </div>

        {askError ? (
          <p className={styles.askError} role="alert">
            {askError}
          </p>
        ) : null}
        <form className={styles.composer} onSubmit={submit}>
          <Icon name="psychology_alt" size="1.25rem" className={styles.composerIcon} />
          <textarea
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask anything about your business performance..."
            aria-label="Your question"
            maxLength={2000}
            disabled={Boolean(pending)}
          />
          <button type="submit" className={styles.send} aria-label="Submit question" disabled={!input.trim() || Boolean(pending)}>
            <Icon name="arrow_upward" size="1.125rem" />
          </button>
        </form>
      </Card>
    </div>
  );
}
