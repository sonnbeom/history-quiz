import { lazy, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import './style.css'

const Admin = lazy(() => import('./Admin'))
const admin = /^\/admin\/?$/.test(location.pathname)

createRoot(document.getElementById('root')!).render(admin ? <Suspense><Admin /></Suspense> : <App />)
