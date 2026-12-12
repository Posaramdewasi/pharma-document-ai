import { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';

import { useAuth } from '../../auth/useAuth';
import { StatusBadge } from '../ui/StatusBadge';

interface NavItem {
  readonly to: string;
  readonly label: string;
  readonly end?: boolean;
}

const CORE_NAV_ITEMS: readonly NavItem[] = [
  { to: '/dashboard', label: 'Dashboard', end: true },
  { to: '/documents', label: 'Documents', end: true },
  { to: '/documents/upload', label: 'Upload', end: true },
  { to: '/chat', label: 'AI Chat' },
  { to: '/conversations', label: 'Conversations', end: true },
];

const ADMIN_NAV_ITEMS: readonly NavItem[] = [
  { to: '/admin', label: 'Admin Dashboard', end: true },
  { to: '/admin/users', label: 'User Management', end: true },
];

export function AppShell() {
  const { profile, session, isAdmin, logout } = useAuth();
  const [drawerOpenPath, setDrawerOpenPath] = useState<string | null>(null);
  const [signingOut, setSigningOut] = useState(false);
  const location = useLocation();
  const mobileMenuOpen = drawerOpenPath === location.pathname;

  useEffect(() => {
    if (!mobileMenuOpen) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setDrawerOpenPath(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileMenuOpen]);

  const handleLogout = async () => {
    setSigningOut(true);
    try {
      await logout();
    } finally {
      setSigningOut(false);
    }
  };

  const displayName =
    profile?.full_name || session?.user.email || `User ${profile?.id.slice(0, 8) ?? ''}`;

  const renderNavLinks = () => (
    <>
      <div className="nav-section">
        <span className="nav-section-title">Workspace</span>
        <ul className="nav-list">
          {CORE_NAV_ITEMS.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                end={item.end}
                onClick={() => setDrawerOpenPath(null)}
                className={({ isActive }) =>
                  `nav-link ${isActive ? 'nav-link-active' : ''}`
                }
              >
                {item.label}
              </NavLink>
            </li>
          ))}
        </ul>
      </div>

      {isAdmin ? (
        <div className="nav-section">
          <span className="nav-section-title">Administration</span>
          <ul className="nav-list">
            {ADMIN_NAV_ITEMS.map((item) => (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) =>
                    `nav-link ${isActive ? 'nav-link-active' : ''}`
                  }
                >
                  {item.label}
                </NavLink>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </>
  );

  return (
    <div className="app-shell">
      <aside className="sidebar-desktop" aria-label="Primary navigation">
        <div className="brand-header">
          <div className="brand-mark" aria-hidden="true">
            Rx
          </div>
          <div className="brand-copy">
            <span className="brand-name">Pharma Document AI</span>
            <span className="brand-subtitle">Controlled Intelligence</span>
          </div>
        </div>

        <nav className="sidebar-nav">{renderNavLinks()}</nav>

        <div className="sidebar-footer">
          <div className="user-summary">
            <div className="user-identity">
              <span className="user-name" title={displayName}>
                {displayName}
              </span>
              {session?.user.email && profile?.full_name ? (
                <span className="user-email" title={session.user.email}>
                  {session.user.email}
                </span>
              ) : null}
            </div>
            {profile ? <StatusBadge value={profile.role} /> : null}
          </div>
          <button
            type="button"
            className="btn btn-sidebar-logout"
            disabled={signingOut}
            onClick={() => void handleLogout()}
          >
            {signingOut ? 'Signing out...' : 'Sign Out'}
          </button>
        </div>
      </aside>

      <div className="app-main-column">
        <header className="mobile-header">
          <button
            type="button"
            className="mobile-menu-btn"
            aria-label="Open navigation menu"
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-navigation-drawer"
            onClick={() => setDrawerOpenPath(location.pathname)}
          >
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <line x1="3" y1="6" x2="21" y2="6" />
              <line x1="3" y1="12" x2="21" y2="12" />
              <line x1="3" y1="18" x2="21" y2="18" />
            </svg>
          </button>
          <span className="mobile-brand-name">Pharma Document AI</span>
          {profile ? <StatusBadge value={profile.role} /> : null}
        </header>

        {mobileMenuOpen ? (
          <div
            className="mobile-drawer-backdrop"
            role="presentation"
            onClick={() => setDrawerOpenPath(null)}
          >
            <aside
              id="mobile-navigation-drawer"
              className="mobile-drawer"
              aria-label="Mobile navigation"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="mobile-drawer-header">
                <span className="brand-name">Pharma Document AI</span>
                <button
                  type="button"
                  className="mobile-close-btn"
                  aria-label="Close navigation menu"
                  onClick={() => setDrawerOpenPath(null)}
                >
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <line x1="18" y1="6" x2="6" y2="18" />
                    <line x1="6" y1="6" x2="18" y2="18" />
                  </svg>
                </button>
              </div>
              <nav className="sidebar-nav">{renderNavLinks()}</nav>
              <div className="sidebar-footer">
                <div className="user-summary">
                  <div className="user-identity">
                    <span className="user-name">{displayName}</span>
                  </div>
                  {profile ? <StatusBadge value={profile.role} /> : null}
                </div>
                <button
                  type="button"
                  className="btn btn-sidebar-logout"
                  disabled={signingOut}
                  onClick={() => void handleLogout()}
                >
                  {signingOut ? 'Signing out...' : 'Sign Out'}
                </button>
              </div>
            </aside>
          </div>
        ) : null}

        <main className="main-content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
