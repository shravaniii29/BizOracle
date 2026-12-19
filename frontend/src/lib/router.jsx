// A minimal path router (history API), so the app needs no router dependency.
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

const RouterContext = createContext(null);

function current() {
  return { path: window.location.pathname || "/", search: window.location.search };
}

export function RouterProvider({ children }) {
  const [location, setLocation] = useState(current);

  useEffect(() => {
    const onPop = () => setLocation(current());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const navigate = useCallback((to, { replace = false, state = null } = {}) => {
    const url = new URL(to, window.location.origin);
    const same = url.pathname === window.location.pathname && url.search === window.location.search;
    if (replace || same) window.history.replaceState(state, "", url.pathname + url.search + url.hash);
    else window.history.pushState(state, "", url.pathname + url.search + url.hash);
    setLocation({ path: url.pathname, search: url.search });
    if (url.hash) {
      requestAnimationFrame(() => document.getElementById(url.hash.slice(1))?.scrollIntoView({ behavior: "smooth" }));
    } else if (!same) {
      window.scrollTo({ top: 0 });
    }
  }, []);

  const value = useMemo(() => ({ ...location, navigate }), [location, navigate]);
  return <RouterContext.Provider value={value}>{children}</RouterContext.Provider>;
}

export function useRouter() {
  return useContext(RouterContext);
}

export function useQueryParam(name) {
  const { search } = useRouter();
  return new URLSearchParams(search).get(name);
}

/** An <a> that navigates without a page load (modifier-clicks still open a new tab). */
export function Link({ to, onClick, children, ...rest }) {
  const { navigate } = useRouter();
  const handle = (event) => {
    onClick?.(event);
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
      return;
    event.preventDefault();
    navigate(to);
  };
  return (
    <a href={to} onClick={handle} {...rest}>
      {children}
    </a>
  );
}
