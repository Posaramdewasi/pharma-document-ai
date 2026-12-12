import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';

import { AuthProvider } from './auth/AuthContext';
import { AdminRoute, ProtectedRoute, PublicOnlyRoute } from './auth/RouteGuards';
import { useAuth } from './auth/useAuth';
import { AppShell } from './components/layout/AppShell';
import { LoadingSpinner } from './components/ui/LoadingSpinner';

const LoginPage = lazy(() =>
  import('./pages/LoginPage').then((m) => ({ default: m.LoginPage })),
);
const SignupPage = lazy(() =>
  import('./pages/SignupPage').then((m) => ({ default: m.SignupPage })),
);
const EmployeeDashboardPage = lazy(() =>
  import('./pages/EmployeeDashboardPage').then((m) => ({
    default: m.EmployeeDashboardPage,
  })),
);
const AdminDashboardPage = lazy(() =>
  import('./pages/AdminDashboardPage').then((m) => ({
    default: m.AdminDashboardPage,
  })),
);
const DocumentLibraryPage = lazy(() =>
  import('./pages/DocumentLibraryPage').then((m) => ({
    default: m.DocumentLibraryPage,
  })),
);
const DocumentUploadPage = lazy(() =>
  import('./pages/DocumentUploadPage').then((m) => ({
    default: m.DocumentUploadPage,
  })),
);
const DocumentDetailPage = lazy(() =>
  import('./pages/DocumentDetailPage').then((m) => ({
    default: m.DocumentDetailPage,
  })),
);
const AdminUsersPage = lazy(() =>
  import('./pages/AdminUsersPage').then((m) => ({ default: m.AdminUsersPage })),
);
const ChatPage = lazy(() =>
  import('./pages/ChatPage').then((m) => ({ default: m.ChatPage })),
);
const ConversationsPage = lazy(() =>
  import('./pages/ConversationsPage').then((m) => ({
    default: m.ConversationsPage,
  })),
);
const NotFoundPage = lazy(() =>
  import('./pages/NotFoundPage').then((m) => ({ default: m.NotFoundPage })),
);

function RouteLoadingFallback() {
  return (
    <div className="centered-status-screen">
      <LoadingSpinner label="Loading view..." size="lg" />
    </div>
  );
}

function RootRedirect() {
  const { status, profile } = useAuth();

  if (status === 'loading') {
    return (
      <div className="centered-status-screen">
        <LoadingSpinner label="Loading workspace..." size="lg" />
      </div>
    );
  }

  if (status === 'authenticated' && profile !== null) {
    return <Navigate to={profile.role === 'admin' ? '/admin' : '/dashboard'} replace />;
  }

  return <Navigate to="/login" replace />;
}

export function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Suspense fallback={<RouteLoadingFallback />}>
          <Routes>
            <Route path="/" element={<RootRedirect />} />

            <Route element={<PublicOnlyRoute />}>
              <Route path="/login" element={<LoginPage />} />
              <Route path="/signup" element={<SignupPage />} />
            </Route>

            <Route element={<ProtectedRoute />}>
              <Route element={<AppShell />}>
                <Route path="/dashboard" element={<EmployeeDashboardPage />} />
                <Route path="/documents" element={<DocumentLibraryPage />} />
                <Route path="/documents/upload" element={<DocumentUploadPage />} />
                <Route path="/documents/:id" element={<DocumentDetailPage />} />
                <Route path="/chat" element={<ChatPage />} />
                <Route path="/chat/:conversationId" element={<ChatPage />} />
                <Route path="/conversations" element={<ConversationsPage />} />

                <Route element={<AdminRoute />}>
                  <Route path="/admin" element={<AdminDashboardPage />} />
                  <Route path="/admin/users" element={<AdminUsersPage />} />
                </Route>
              </Route>
            </Route>

            <Route path="*" element={<NotFoundPage />} />
          </Routes>
        </Suspense>
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;
