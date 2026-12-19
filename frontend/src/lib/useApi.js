import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Runs `loader` (which returns a promise) whenever `deps` change.
 * `loader` returning null means "not ready yet" (for example the period is still unknown).
 */
export function useApi(loader, deps) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const [tick, setTick] = useState(0);
  const loaderRef = useRef(loader);
  loaderRef.current = loader;

  useEffect(() => {
    let alive = true;
    const promise = loaderRef.current();
    if (!promise) {
      setState({ data: null, error: null, loading: true });
      return undefined;
    }
    setState((s) => ({ data: s.data, error: null, loading: true }));
    promise.then(
      (data) => alive && setState({ data, error: null, loading: false }),
      (error) => alive && setState({ data: null, error, loading: false }),
    );
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { ...state, reload };
}

/** Settle every promise; failures become {error} so one failing card never blanks a page. */
export function settle(promises) {
  return Promise.all(
    promises.map((p) =>
      Promise.resolve(p).then(
        (value) => ({ value, error: null }),
        (error) => ({ value: null, error }),
      ),
    ),
  );
}
