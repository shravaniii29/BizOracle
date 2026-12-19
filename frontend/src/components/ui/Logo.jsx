import styles from "./Logo.module.css";

/**
 * The BizOracle logo: the supplied mark with only the outside background made transparent and tightly
 * cropped (the hexagon, "zO" lettering and colours are the original pixels). It is sized by height and keeps
 * its proportions: 40 px on the landing page, 36 px in the dashboard sidebar (see Logo.module.css).
 * The `size` prop is accepted for compatibility with existing call sites but no longer sets the size.
 */
export const LOGO_SRC = "/brand/bizoracle-logo.png";
const WIDTH = 431;
const HEIGHT = 487;

// eslint-disable-next-line no-unused-vars
export default function Logo({ size, className = "" }) {
  return (
    <img
      src={LOGO_SRC}
      alt="BizOracle logo"
      width={WIDTH}
      height={HEIGHT}
      className={`${styles.logo} ${className}`}
      decoding="async"
    />
  );
}
