"""
Copyright (c) 2020 University of Southern California
See full notice in LICENSE.md
Omid G. Sani and Maryam M. Shanechi
Shanechi Lab, University of Southern California

Tests the PSIDModel class
"""

import unittest
import sys, os, copy

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from scipy import linalg
import numpy as np

from PSID.PSIDModel import PSIDModel
from PSID.PrepModel import PrepModel
from PSID.sim_tools import getSysSettingsFromSysCode, generateRandomLinearModel
from PSID.evaluation import evalPrediction, evalSysId, computeLSSMIdError

numTests = 10  # Increase this for a slower but more thorough test


class TestPSID(unittest.TestCase):
    """Unit tests for the PSIDModel class."""

    def test_PSID(self):
        """Tests the main PSID algorithm on random linear models."""
        np.random.seed(42)

        sysCode = "nyR1_10_nzR1_10_NxR1_2_N1R0_2"
        sysSettings = getSysSettingsFromSysCode(sysCode)

        N = int(1e4)
        iY, iZ = 9, 11  # Neural/Behavior Horizons

        failInds = []
        failErrs = []
        # numTests = 10
        for ci in range(numTests):
            with self.subTest(ci=ci):
                sOrig, sysU, zErrSys = generateRandomLinearModel(sysSettings)
                s = copy.deepcopy(sOrig)

                Y, X = s.generateRealizationWithKF(N)
                Z = s.generateObservationFromStates(X, u=None, param_names=["Cz", "Dz"])

                sId = PSIDModel(nx=s.state_dim, n1=s.zDims.size, iY=iY, iZ=iZ)
                sId.fit(Y, Z, time_first=True)
                err = evalSysId(sId, Y, Z, Y, Z, trueSys=s)[0]
                err.update(computeLSSMIdError(s, sId.model))

                params = [
                    "AErrNormed",
                    "CErrNormed",
                    "GErrNormed",
                    "YCovErrNormed",
                    "KErrNormed",
                ]
                if s.zDims.size > 0:
                    params.extend(["CzErrNormed", "zEigErrNFN"])

                # Test that identification works even with non-zero mean signals
                YMean = np.random.randn(Y.shape[-1]) * 100
                ZMean = np.random.randn(Z.shape[-1]) * 100
                Y = Y - np.mean(Y, axis=0)
                Z = Z - np.mean(Z, axis=0)
                sId3 = PSIDModel(nx=s.state_dim, n1=s.zDims.size, iY=iY, iZ=iZ)
                sId3.fit(Y + YMean, Z + ZMean, time_first=True)
                sWithMeans = copy.deepcopy(s)
                sWithMeans.YPrepModel = PrepModel(YMean, remove_mean=True)
                sWithMeans.ZPrepModel = PrepModel(ZMean, remove_mean=True)
                err3 = evalSysId(
                    sId3, Y + YMean, Z + ZMean, Y + YMean, Z + ZMean, trueSys=sWithMeans
                )[0]
                err3.update(computeLSSMIdError(sWithMeans, sId3.model))

                # Test that it also works if time_first = False
                sId4 = PSIDModel(nx=s.state_dim, n1=s.zDims.size, iY=iY, iZ=iZ)
                sId4.fit((Y + YMean).T, (Z + ZMean).T, time_first=False)
                err4 = evalSysId(
                    sId4, Y + YMean, Z + ZMean, Y + YMean, Z + ZMean, trueSys=sWithMeans
                )[0]
                err4.update(computeLSSMIdError(sWithMeans, sId4.model))

                # Test decoding
                allZp, allYp, allXp = sId3.predict(Y + YMean, U=None)
                innovCovEmp = np.cov(allYp - Y, rowvar=False)
                # np.testing.assert_allclose(innovCovEmp, s.innovCov, rtol=1e-1)

                sId3_cp = copy.deepcopy(sId3)
                sId3_cp.model.YPrepModel = None
                sId3_cp.model.ZPrepModel = None
                allZp2, allYp2, allXp2 = sId3_cp.predict(Y, U=None)

                # Test that it also works with trial based data
                sId2 = PSIDModel(nx=s.state_dim, n1=s.zDims.size, iY=iY, iZ=iZ)
                num_trials = 10
                trial_samples = list(
                    np.random.randint(
                        0.9 * N / num_trials, 1.1 * N / num_trials, num_trials - 1
                    )
                )
                trial_samples.append(N - sum(trial_samples))
                YTrials = [Y[: trial_samples[0], :]] + [
                    Y[
                        np.cumsum(trial_samples)[tInd - 1] : np.cumsum(trial_samples)[
                            tInd
                        ],
                        :,
                    ]
                    for tInd, samples in enumerate(trial_samples)
                    if tInd > 0
                ]
                ZTrials = [Z[: trial_samples[0], :]] + [
                    Z[
                        np.cumsum(trial_samples)[tInd - 1] : np.cumsum(trial_samples)[
                            tInd
                        ],
                        :,
                    ]
                    for tInd, samples in enumerate(trial_samples)
                    if tInd > 0
                ]
                sId2.fit(YTrials, ZTrials, time_first=True)
                err2 = evalSysId(sId2, Y, Z, Y, Z, trueSys=s)[0]
                err2.update(computeLSSMIdError(s, sId2.model))

                try:
                    # Verify identification errors are within tolerance
                    np.testing.assert_array_less(
                        [err[p] for p in params],
                        5e-2,
                        err_msg="Error too large for some params {}".format(params),
                    )
                    np.testing.assert_array_less(
                        [err2[p] for p in params],
                        5e-2,
                        err_msg="Error too large for some params {}".format(params),
                    )
                    np.testing.assert_array_less(
                        [err3[p] for p in params],
                        5e-2,
                        err_msg="Error too large for some params {}".format(params),
                    )
                    np.testing.assert_array_less(
                        [err4[p] for p in params],
                        5e-2,
                        err_msg="Error too large for some params {}".format(params),
                    )

                    # Verify decoding accuracy
                    np.testing.assert_allclose(allXp2, allXp, rtol=1e-3)
                    np.testing.assert_allclose(allZp2, allZp - ZMean, atol=1e-6)
                    np.testing.assert_allclose(allYp2, allYp - YMean, atol=1e-6)
                except Exception as e:
                    failInds.append(ci)
                    failErrs.append(e)

        if len(failInds) > 0:
            raise (
                Exception(
                    "{} => {}/{} random systems (indices: {}) failed: \n{}".format(
                        self.id(), len(failInds), numTests, failInds, failErrs
                    )
                )
            )
        else:
            print(
                "{} => Ok: Tested with {} random systems, all were ok!".format(
                    self.id(), numTests
                )
            )

    def test_PSIDModelFit_doest_change_inputs(self):
        """Tests that fitting the model does not modify the input data."""
        np.random.seed(42)

        N = int(1e3)

        horizon = 5

        # numTests = 10
        for ci in range(numTests):
            ny, nz, nu, nx, n1 = np.random.randint(1, 10, 5)

            YMean = 10 * np.random.randn(1, ny)
            ZMean = 10 * np.random.randn(1, nz)
            UMean = 10 * np.random.randn(1, nu)

            YStd = 10 * np.random.randn(1, ny)
            ZStd = 10 * np.random.randn(1, nz)
            UStd = 10 * np.random.randn(1, nu)

            Y = np.random.randn(N, ny) * YStd + YMean
            Z = np.random.randn(N, nz) * ZStd + ZMean
            U = np.random.randn(N, nu) * UStd + UMean

            YBU = copy.deepcopy(Y)
            ZBU = copy.deepcopy(Z)
            UBU = copy.deepcopy(U)

            sId = PSIDModel(nx=nx, n1=n1, iY=horizon)
            sId.fit(Y, Z, time_first=True)
            np.testing.assert_equal(Y, YBU)
            np.testing.assert_equal(Z, ZBU)
            np.testing.assert_equal(U, UBU)

            sId = PSIDModel(nx=nx, n1=n1, iY=horizon)
            sId.fit(Y, Z, time_first=True)
            np.testing.assert_equal(Y, YBU)
            np.testing.assert_equal(Z, ZBU)
            np.testing.assert_equal(U, UBU)

    def test_PSIDModel_filtering_and_smoothing(self):
        """Tests PSIDModel prediction, filtering, and smoothing (including bw_on_residual_y)."""
        np.random.seed(42)

        sysCode = "nyR5_10_nzR5_10_NxR2_4_N1R2_2_NeR0_0_S0_xNScLR1e-1_1e+1_yNScLR1e-1_1e+1_zSNRLR1e+1_1e+2_icdf_pbeta2_1_"
        sysSettings = getSysSettingsFromSysCode(sysCode)

        N = int(2e4)
        nTrain = int(1e4)
        horizon = 5

        for ci in range(3):
            with self.subTest(ci=ci):
                s, _, zErrSys = generateRandomLinearModel(sysSettings)
                Y, X = s.generateRealization(N)
                Z = s.generateObservationFromStates(X, u=None, param_names=["Cz", "Dz"])
                if zErrSys is not None:
                    eps, _ = zErrSys.generateRealization(N)
                    Z += eps

                YTrain, YTest = Y[:nTrain], Y[nTrain:]
                ZTrain, ZTest = Z[:nTrain], Z[nTrain:]

                # Default smoothing enables both bw_on_residual and bw_on_residual_y
                sId = PSIDModel(
                    nx=s.state_dim, n1=s.zDims.size, i=horizon, updateKfKv=True
                )
                self.assertTrue(sId.bw_on_residual)
                self.assertTrue(sId.bw_on_residual_y)
                sId.fit(YTrain, ZTrain)

                for mode, idealKwargs in [
                    ("prediction", {}),
                    ("filtering", {"useXFilt": True}),
                    ("smoothing", {"useXSmooth": True}),
                ]:
                    sId.set_default_inference(mode)
                    zPred = sId.predict(YTest)[0]
                    zIdeal = s.predict(YTest, **idealKwargs)[0]
                    r2Model = np.mean(evalPrediction(ZTest, zPred, "R2"))
                    r2Ideal = np.mean(evalPrediction(ZTest, zIdeal, "R2"))
                    self.assertLess(abs(r2Model - r2Ideal), 1e-2)

                # Test smoothing with non-zero means and time_first=False
                sId.set_default_inference("smoothing")
                zSmthZeroMean = sId.predict(YTest)[0]

                YMean = np.random.randn(Y.shape[-1]) * 50
                ZMean = np.random.randn(Z.shape[-1]) * 50
                sIdMean = PSIDModel(
                    nx=s.state_dim,
                    n1=s.zDims.size,
                    i=horizon,
                    default_inference="smoothing",
                    updateKfKv=True,
                )
                sIdMean.fit((YTrain + YMean).T, (ZTrain + ZMean).T, time_first=False)
                zSmthWithMean = sIdMean.predict(YTest + YMean)[0]
                np.testing.assert_allclose(
                    zSmthWithMean - ZMean, zSmthZeroMean, atol=1e-5
                )

                # Test alternative bw_on_residual options and defaults
                sIdNoResY = PSIDModel(
                    nx=s.state_dim,
                    n1=s.zDims.size,
                    i=horizon,
                    default_inference="smoothing",
                    bw_on_residual_y=False,
                    updateKfKv=True,
                )
                self.assertTrue(sIdNoResY.bw_on_residual)
                self.assertFalse(sIdNoResY.bw_on_residual_y)
                sIdNoResY.fit(YTrain, ZTrain)
                zNoResY = sIdNoResY.predict(YTest)[0]
                r2NoResY = np.mean(evalPrediction(ZTest, zNoResY, "R2"))
                self.assertGreater(r2NoResY, 0.5)

                sIdNoRes = PSIDModel(
                    nx=s.state_dim,
                    n1=s.zDims.size,
                    i=horizon,
                    default_inference="smoothing",
                    bw_on_residual=False,
                    updateKfKv=True,
                )
                self.assertFalse(sIdNoRes.bw_on_residual)
                self.assertFalse(sIdNoRes.bw_on_residual_y)
                sIdNoRes.fit(YTrain, ZTrain)
                zNoRes = sIdNoRes.predict(YTest)[0]
                r2NoRes = np.mean(evalPrediction(ZTest, zNoRes, "R2"))
                self.assertGreater(r2NoRes, 0.5)

        # Test trial-based smoothing (list of arrays)
        YTrials = [YTrain[: nTrain // 2], YTrain[nTrain // 2 :]]
        ZTrials = [ZTrain[: nTrain // 2], ZTrain[nTrain // 2 :]]
        YTestTrials = [YTest[: nTrain // 2], YTest[nTrain // 2 :]]
        ZTestTrials = [ZTest[: nTrain // 2], ZTest[nTrain // 2 :]]
        sIdTrials = PSIDModel(
            nx=s.state_dim,
            n1=s.zDims.size,
            i=horizon,
            default_inference="smoothing",
            updateKfKv=True,
        )
        sIdTrials.fit(YTrials, ZTrials)
        zPredTrials = sIdTrials.predict(YTestTrials)[0]
        self.assertEqual(len(zPredTrials), len(YTestTrials))
        r2Trials = np.mean(
            evalPrediction(
                np.concatenate(ZTestTrials, axis=0),
                np.concatenate(zPredTrials, axis=0),
                "R2",
            )
        )
        r2IdealLast = np.mean(
            evalPrediction(ZTest, s.predict(YTest, useXSmooth=True)[0], "R2")
        )
        self.assertLess(abs(r2Trials - r2IdealLast), 2e-2)

    def test_evalSysId_backward_filtering_gain(self):
        """Tests forward and backward fltCzKf ground-truth evaluation in evalSysId."""
        np.random.seed(7)

        sysCode = "nyR5_6_nzR3_4_NxR2_2_N1R2_2_NeR0_0_S0_xNScLR1e-1_1e+1_yNScLR1e-1_1e+1_zSNRLR1e+1_1e+2_icdf_pbeta2_1_"
        sysSettings = getSysSettingsFromSysCode(sysCode)

        s, _, zErrSys = generateRandomLinearModel(sysSettings)
        N = int(5e4)
        Y, X = s.generateRealization(N)
        Z = s.generateObservationFromStates(X, u=None, param_names=["Cz", "Dz"])
        if zErrSys is not None:
            eps, _ = zErrSys.generateRealization(N)
            Z += eps

        # When bw_on_residual=False, modelBW identifies the backward stochastic model directly,
        # so its learned fltCzKfBW should match {Cz}_{bw} {Kf}_{bw} + (S^b_{yz})^T (innovCov_bw)^{-1}.
        sId = PSIDModel(
            nx=s.state_dim,
            n1=s.zDims.size,
            i=5,
            default_inference="smoothing",
            bw_on_residual=False,
            updateKfKv=True,
        )
        sId.fit(Y, Z)
        sOrigCopy = copy.deepcopy(s)
        perf = evalSysId(sId, Y, Z, Y, Z, trueSys=s)[0]

        # Caller's trueSys should not be mutated with derived fltCzKf attribute
        self.assertEqual(hasattr(s, "fltCzKf"), hasattr(sOrigCopy, "fltCzKf"))
        self.assertIn("fltCzKfErrNormed", perf)
        self.assertIn("fltCzKfBWErrNormed", perf)
        self.assertLess(perf["fltCzKfErrNormed"], 5e-2)
        self.assertLess(perf["fltCzKfBWErrNormed"], 5e-2)

    def test_IPSID(self):
        """Tests PSIDModel with external input U (IPSID) across continuous, trial-based, filtering/smoothing, n3, and hyperparam search."""
        from PSID.MatHelper import loadmat

        np.random.seed(42)
        example_dir = os.path.join(os.path.dirname(__file__), "..", "example")
        data = loadmat(os.path.join(example_dir, "sample_model_IPSID.mat"))

        N = int(1e4)
        uSys = data["uSys"]
        from PSID.LSSM import LSSM

        u, _ = LSSM(params=uSys).generateRealization(N)
        trueSys = LSSM(params=data["trueSys"])
        trueSys.Dz = trueSys.dz
        y, x = trueSys.generateRealization(N, u=u)
        z = (trueSys.Cz @ x.T).T + (trueSys.Dz @ u.T).T
        _, x_eps = LSSM(params=data["epsSys"]).generateRealization(N)
        z += (LSSM(params=data["epsSys"]).Cz @ x_eps.T).T

        yTrain, yTest = y[:5000], y[5000:]
        zTrain, zTest = z[:5000], z[5000:]
        uTrain, uTest = u[:5000], u[5000:]

        # Continuous + prediction / filtering (smoothing is disallowed for U)
        m = PSIDModel(nx=6, n1=2, i=10)
        m.fit(yTrain, zTrain, U=uTrain)
        r2_by_mode = {}
        for mode in ["prediction", "filtering"]:
            m.set_default_inference(mode)
            zp, yp, _ = m.predict(yTest, U=uTest)
            r2_by_mode[mode] = np.mean(evalPrediction(zTest, zp, "R2"))
            self.assertGreater(np.mean(evalPrediction(yTest, yp, "R2")), 0.7)
        self.assertGreater(r2_by_mode["prediction"], 0.85)
        self.assertGreaterEqual(r2_by_mode["filtering"], r2_by_mode["prediction"])

        m.set_default_inference("smoothing")
        with self.assertRaises(ValueError):
            m.predict(yTest, U=uTest)
        with self.assertRaises(ValueError):
            PSIDModel(nx=2, n1=2, i=10, default_inference="smoothing").fit(
                yTrain, zTrain, U=uTrain
            )

        # time_first=False
        m_tf = PSIDModel(nx=2, n1=2, i=10)
        m_tf.fit(yTrain.T, zTrain.T, U=uTrain.T, time_first=False)
        zp_tf, _, _ = m_tf.predict(yTest, U=uTest)
        self.assertGreater(np.mean(evalPrediction(zTest, zp_tf, "R2")), 0.85)

        # Trial-based
        yTr = [yTrain[:2500], yTrain[2500:]]
        zTr = [zTrain[:2500], zTrain[2500:]]
        uTr = [uTrain[:2500], uTrain[2500:]]
        yTe = [yTest[:2500], yTest[2500:]]
        zTe = [zTest[:2500], zTest[2500:]]
        uTe = [uTest[:2500], uTest[2500:]]
        m_tr = PSIDModel(nx=2, n1=2, i=10)
        m_tr.fit(yTr, zTr, U=uTr)
        zp_tr, _, _ = m_tr.predict(yTe, U=uTe)
        self.assertEqual(len(zp_tr), 2)
        self.assertGreater(
            np.mean(evalPrediction(np.concatenate(zTe), np.concatenate(zp_tr), "R2")),
            0.85,
        )

        # Hyperparameter search with U (use compact slice for fast test runtime)
        m_hp = PSIDModel(
            nx=4,
            hyper_param_settings={
                "folds": 2,
                "min_cpu_for_parallel": 999,
                "n1_values": [1, 2],
                "iY_values": [10],
                "iZ_values": [10],
            },
        )
        m_hp.fit(yTrain[:1500], zTrain[:1500], U=uTrain[:1500])
        self.assertEqual(m_hp.param_selected["n1"], 2)

        # n3 > 0 (additional steps)
        data2 = loadmat(os.path.join(example_dir, "sample_model_IPSID_add_step.mat"))
        u2, _ = LSSM(params=data2["uSys"]).generateRealization(N)
        trueSys2 = LSSM(params=data2["trueSys"])
        y2, x2 = trueSys2.generateRealization(N, u=u2)
        z2 = (trueSys2.Cz @ x2.T).T
        _, x_eps2 = LSSM(params=data2["epsSys"]).generateRealization(N)
        z2 += (LSSM(params=data2["epsSys"]).Cz @ x_eps2.T).T
        m2 = PSIDModel(nx=6, n1=2, n3=2, i=10)
        m2.fit(
            y2[:5000],
            z2[:5000],
            U=u2[:5000],
            remove_nonYrelated_fromX1=True,
            n_pre=4,
        )
        zp2, _, _ = m2.predict(y2[5000:], U=u2[5000:])
        self.assertEqual(m2.model.state_dim, 6)
        self.assertGreater(np.mean(evalPrediction(z2[5000:], zp2, "R2")), 0.4)

    def test_evalSysId_passes_UTest_and_computes_decoding_metrics(self):
        """Verifies evalSysId forwards UTest and populates ordinary & multi-step decoding metrics."""
        from PSID.LSSM import LSSM
        from PSID.MatHelper import loadmat

        np.random.seed(123)
        example_dir = os.path.join(os.path.dirname(__file__), "..", "example")
        data = loadmat(os.path.join(example_dir, "sample_model_IPSID.mat"))
        N = 4000
        u, _ = LSSM(params=data["uSys"]).generateRealization(N)
        trueSys = LSSM(params=data["trueSys"])
        trueSys.Dz = trueSys.dz
        y, x = trueSys.generateRealization(N, u=u)
        z = (trueSys.Cz @ x.T).T + (trueSys.Dz @ u.T).T

        m = PSIDModel(nx=6, n1=2, i=10)
        m.fit(y[:2000], z[:2000], U=u[:2000])

        perf_with_u, zp_with_u, _, _ = evalSysId(
            m, YTest=y[2000:], ZTest=z[2000:], UTest=u[2000:]
        )
        perf_no_u, zp_no_u, _, _ = evalSysId(m, YTest=y[2000:], ZTest=z[2000:])

        self.assertIn("meanR2", perf_with_u)
        self.assertIn("meanyR2", perf_with_u)
        expected_r2 = float(np.mean(evalPrediction(z[2000:], zp_with_u, "R2")))
        self.assertAlmostEqual(perf_with_u["meanR2"], expected_r2, places=6)
        self.assertGreater(perf_with_u["meanR2"], perf_no_u["meanR2"] + 0.05)

        # Multi-step evalSysId
        m_ms = PSIDModel(nx=4, n1=2, i=5, steps_ahead=[1, 3])
        m_ms.fit(y[:2000], z[:2000])
        perf_ms, zp_ms, yp_ms, xp_ms = evalSysId(m_ms, YTest=y[2000:], ZTest=z[2000:])
        self.assertEqual(len(zp_ms), 2)
        self.assertIn("meanR2", perf_ms)
        self.assertIn("meanR2_3step", perf_ms)

    def test_trial_boundaries_preserved_in_gain_fitting(self):
        """Verifies updateFilteringParam builds Hankel windows per trial without crossing boundaries."""
        from unittest.mock import patch

        psid_model_mod = sys.modules["PSID.PSIDModel"]

        np.random.seed(7)
        sys_settings = getSysSettingsFromSysCode("nyR4_4_nzR3_3_NxR3_3_N1R2_2")
        s, _, _ = generateRandomLinearModel(sys_settings)
        trial_lens = [300, 350, 400]
        y_trials, z_trials = [], []
        for n_t in trial_lens:
            yt, xt = s.generateRealizationWithKF(n_t)
            zt = (s.Cz @ xt.T).T
            y_trials.append(yt)
            z_trials.append(zt)

        recorded_rows = []
        orig_rrr = psid_model_mod.ReducedRankRegressor

        def spy_rrr(X, Y, rank, *args, **kwargs):
            recorded_rows.append((X.shape[0], Y.shape[0]))
            return orig_rrr(X, Y, rank, *args, **kwargs)

        m = PSIDModel(nx=3, n1=2, i=4, default_inference="smoothing")
        with patch.object(psid_model_mod, "ReducedRankRegressor", side_effect=spy_rrr):
            m.fit(y_trials, z_trials)

        expected_rows = sum(n_t - (2 * 3 - 1) for n_t in trial_lens)
        # Called twice: once for forward gain, once for backward gain
        self.assertEqual(len(recorded_rows), 2)
        for x_rows, y_rows in recorded_rows:
            self.assertEqual(x_rows, expected_rows)
            self.assertEqual(y_rows, expected_rows)

    def test_wrapper_nx_tuning_and_steps_ahead(self):
        """Verifies omitting nx, specifying nx_values, and steps_ahead=[1, 3] on PSIDModel."""
        np.random.seed(11)
        sys_settings = getSysSettingsFromSysCode("nyR4_4_nzR2_2_NxR3_3_N1R2_2")
        s, _, _ = generateRandomLinearModel(sys_settings)
        y, x = s.generateRealizationWithKF(600)
        z = (s.Cz @ x.T).T

        # 1) Omitting nx tunes nx without crashing
        m_auto = PSIDModel(
            n1=1,
            iY=3,
            iZ=3,
            hyper_param_settings={"folds": 2, "min_cpu_for_parallel": 999},
        )
        m_auto.fit(y, z)
        self.assertIsNotNone(m_auto.nx)
        self.assertGreaterEqual(m_auto.nx, 1)

        # 2) nx_values=[2, 3] evaluates both 2 and 3
        m_grid = PSIDModel(
            n1=1,
            iY=3,
            iZ=3,
            hyper_param_settings={
                "nx_values": [2, 3],
                "folds": 2,
                "min_cpu_for_parallel": 999,
            },
        )
        m_grid.fit(y, z)
        evaluated_nx = {p["nx"] for p in m_grid.param_sets}
        self.assertEqual(evaluated_nx, {2, 3})

        # 3) steps_ahead=[1, 3] returns both horizons matching underlying LSSM
        m_steps = PSIDModel(nx=3, n1=2, i=4, steps_ahead=[1, 3])
        m_steps.fit(y[:400], z[:400])
        outs = m_steps.predict(y[400:])
        self.assertEqual(len(outs), 6)
        lssm_outs = m_steps.model.predict(y[400:])
        self.assertEqual(len(lssm_outs), 6)
        for a, b in zip(outs, lssm_outs):
            np.testing.assert_allclose(a, b)

        # 4) Trial-list inner CV, Z=None (NDM) tuning, and time_first=False tuning
        for mode in ["prediction", "filtering", "smoothing"]:
            m_tr_cv = PSIDModel(
                nx=3,
                default_inference=mode,
                hyper_param_settings={
                    "folds": 2,
                    "n1_values": [1, 2],
                    "iY_values": [4],
                    "iZ_values": [4],
                },
            )
            m_tr_cv.fit([y[:300], y[300:]], [z[:300], z[300:]])
            self.assertIn(m_tr_cv.n1, (1, 2))

        m_ndm_hp = PSIDModel(
            hyper_param_settings={
                "folds": 2,
                "nx_values": [2, 3],
                "iY_values": [4],
            }
        )
        m_ndm_hp.fit(y)
        self.assertIn(m_ndm_hp.nx, (2, 3))
        self.assertEqual(m_ndm_hp.n1, 0)

        m_tf_hp = PSIDModel(
            nx=3,
            hyper_param_settings={
                "folds": 2,
                "n1_values": [1, 2],
                "iY_values": [4],
                "iZ_values": [4],
            },
        )
        m_tf_hp.fit(y.T, z.T, time_first=False)
        self.assertIn(m_tf_hp.n1, (1, 2))


if __name__ == "__main__":
    unittest.main()
